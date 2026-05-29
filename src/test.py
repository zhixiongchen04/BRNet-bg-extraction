import numpy as np
import torch
import skimage.io as skio

from tqdm import tqdm
from src.utils.dataset import DatasetSUPPORT_test_stitch
from model.SUPPORT import SUPPORT

device = 'cuda:1' if torch.cuda.is_available() else 'cpu'


def load_state_dict_safely(model_file, map_location):
    load_kwargs = {"map_location": map_location}
    try:
        checkpoint = torch.load(model_file, weights_only=True, **load_kwargs)
    except TypeError:
        checkpoint = torch.load(model_file, **load_kwargs)

    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        checkpoint = checkpoint["state_dict"]

    return checkpoint


def load_demo_tif(data_file):
    demo_tif = torch.from_numpy(skio.imread(data_file).astype(np.float32)).float()

    if demo_tif.ndim == 2:
        demo_tif = demo_tif.unsqueeze(0)
    elif demo_tif.ndim != 3:
        raise ValueError(f"Expected a 2D or 3D image, but got shape {tuple(demo_tif.shape)}")

    return demo_tif


def get_output_stack(denoised_stack, in_channels):
    if in_channels == 1:
        return denoised_stack

    frame_margin = (in_channels - 1) // 2
    return denoised_stack[frame_margin:-frame_margin, :, :]

def validate(test_dataloader, model):
    """
    Validate a model with a test data
    
    Arguments:
        test_dataloader: (Pytorch DataLoader)
            Should be DatasetFRECTAL_test_stitch!
        model: (Pytorch nn.Module)

    Returns:
        denoised_stack: denoised image stack (Numpy array with dimension [T, X, Y])
    """
    with torch.no_grad():
        model.eval()
        # initialize denoised stack to NaN array.
        denoised_stack = np.zeros(test_dataloader.dataset.noisy_image.shape, dtype=np.float32)
        
        # stitching denoised stack
        # insert the results if the stack value was NaN
        # or, half of the output volume
        for _, (noisy_image, _, single_coordinate) in enumerate(tqdm(test_dataloader, desc="validate")):
            noisy_image = noisy_image.to(device) #[b, z, y, x]
            noisy_image_denoised = model(noisy_image)
            T = noisy_image.size(1)
            for bi in range(noisy_image.size(0)): 
                stack_start_w = int(single_coordinate['stack_start_w'][bi])
                stack_end_w = int(single_coordinate['stack_end_w'][bi])
                patch_start_w = int(single_coordinate['patch_start_w'][bi])
                patch_end_w = int(single_coordinate['patch_end_w'][bi])

                stack_start_h = int(single_coordinate['stack_start_h'][bi])
                stack_end_h = int(single_coordinate['stack_end_h'][bi])
                patch_start_h = int(single_coordinate['patch_start_h'][bi])
                patch_end_h = int(single_coordinate['patch_end_h'][bi])

                stack_start_s = int(single_coordinate['init_s'][bi])
                
                denoised_stack[stack_start_s+(T//2), stack_start_h:stack_end_h, stack_start_w:stack_end_w] \
                    = noisy_image_denoised[bi].squeeze()[patch_start_h:patch_end_h, patch_start_w:patch_end_w].cpu()

        # change nan values to 0 and denormalize
        denoised_stack = denoised_stack * test_dataloader.dataset.std_image.numpy() + test_dataloader.dataset.mean_image.numpy()

        return denoised_stack


if __name__ == '__main__':
    # base_data = "./data/neuron/22_4_overlap/"
    # output_base = "./results/stack_fov_overlap/22_4/"
    
    # for i in range(6):
    #     for j in range(8):
    #         ########## Change it with your data ##############
    #         data_file = f"{base_data}/{i}_{j}.tif"
    #         print(f"Processing {data_file}...")
    #         model_file = "./results/saved_models_22_4_overlap/mytest/model_100.pth" # "./results/saved_models/mytest/model_0.pth"
    #         output_file = f"{output_base}/{i}_{j}.tif"
    #         patch_size = [11, 512, 512]
    #         patch_interval = [1, 512, 512]
    #         batch_size = 16    # lower it if memory exceeds.
    #         bs_size = 3    # modify if you changed bs_size when training.
    #         bp_mode = False
    #         ##################################################

    #         model = SUPPORT(in_channels=11, mid_channels=[64, 128, 256, 512, 1024], depth=5,\
    #                 blind_conv_channels=64, one_by_one_channels=[32, 16], last_layer_channels=[64, 32, 16], bs_size=bs_size, bp=bp_mode).to(device)

    #         model.load_state_dict(torch.load(model_file))

    #         demo_tif = torch.from_numpy(skio.imread(data_file).astype(np.float32)).type(torch.FloatTensor)
    #         demo_tif = demo_tif[:, :, :]

    #         testset = DatasetSUPPORT_test_stitch(demo_tif, patch_size=patch_size,\
    #             patch_interval=patch_interval)
    #         testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size)
    #         denoised_stack = validate(testloader, model)
    #         skio.imsave(output_file, denoised_stack[(model.in_channels-1)//2:-(model.in_channels-1)//2, : , :], metadata={'axes': 'TYX'})

    # ######## Change it with your data ##############
    data_file = "./data/neuron/22_4_center/22_4_processed.tif"
    model_file = "./results/saved_models/saved_models_center_22_4/mytest/model_10.pth" # "./results/saved_models/mytest/model_0.pth"
    output_file = "./results/center.tif"
    patch_size = [11, 128, 128]
    patch_interval = [1, 64, 64]
    batch_size = 16    # lower it if memory exceeds.
    bs_size = 3    # modify if you changed bs_size when training.
    bp_mode = False
    ##################################################

    model = SUPPORT(in_channels=11, mid_channels=[64, 128, 256, 512, 1024], depth=5,\
            blind_conv_channels=64, one_by_one_channels=[32, 16], last_layer_channels=[64, 32, 16], bs_size=bs_size, bp=bp_mode).to(device)

    model.load_state_dict(load_state_dict_safely(model_file, device))

    demo_tif = load_demo_tif(data_file)

    testset = DatasetSUPPORT_test_stitch(demo_tif, patch_size=patch_size,\
        patch_interval=patch_interval)
    testloader = torch.utils.data.DataLoader(testset, batch_size=batch_size)
    denoised_stack = validate(testloader, model)
    print(denoised_stack.shape)
    skio.imsave(output_file, get_output_stack(denoised_stack, model.in_channels), metadata={'axes': 'TYX'})
