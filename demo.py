# demo.py (最终健壮版)

import os
# --- 环境设置 (保持不变) ---
os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from pathlib import Path
import shutil
import torch
from torch.backends import cuda, cudnn
import hydra
from omegaconf import DictConfig, OmegaConf
from modules.utils.fetch import fetch_model_module
import cv2
import numpy as np
from tqdm import tqdm
import tifffile as tiff

cuda.matmul.allow_tf32 = True
cudnn.allow_tf32 = True
torch.multiprocessing.set_sharing_strategy('file_system')


@hydra.main(config_path='config', config_name='demo_config', version_base='1.2')
def main(config: DictConfig):
    OmegaConf.to_container(config, resolve=True, throw_on_missing=True)
    print('------ Configuration ------')
    print(OmegaConf.to_yaml(config))
    print('---------------------------')

    device = 'cuda:0' if config.hardware.gpus > 0 else 'cpu'
    
    module = fetch_model_module(config=config)
    module.set_model_to_gpus(device)
    module = module.eval()

    tiff_data_dir = "/data32/yanpei.zhao/project_yolov8/rgb_tsd_6ch/images/train"
    output_parent_dir = "./demo_output_final"

    images_out_put_dir = os.path.join(output_parent_dir, 'images')
    video_out_put_dir = os.path.join(output_parent_dir, 'video')

    if os.path.exists(output_parent_dir):
        shutil.rmtree(output_parent_dir)
    os.makedirs(images_out_put_dir)
    os.makedirs(video_out_put_dir)
    
    tiff_files = sorted([f for f in os.listdir(tiff_data_dir) if f.endswith(('.tiff', '.tif'))])
    if not tiff_files:
        print(f"错误：在文件夹 {tiff_data_dir} 中没有找到任何 .tiff 文件。请检查路径。")
        return

    bbox_color = (0, 255, 0)
    pre_state = None

    print(f"开始处理文件夹中的 {len(tiff_files)} 个TIFF文件...")
    for tiff_filename in tqdm(tiff_files):
        tiff_path = os.path.join(tiff_data_dir, tiff_filename)
        image_6ch_chw = tiff.imread(tiff_path)
        
        target_h, target_w = config.model.backbone.in_res_hw
        dsize = (target_w, target_h)

        image_6ch_hwc = np.transpose(image_6ch_chw, (1, 2, 0))
        resized_image_6ch_hwc = cv2.resize(image_6ch_hwc, dsize, interpolation=cv2.INTER_LINEAR)
        resized_image_6ch_chw = np.transpose(resized_image_6ch_hwc, (2, 0, 1))
        tensor_6ch_chw = torch.from_numpy(resized_image_6ch_chw).float()

        rgb_tensor_chw = tensor_6ch_chw[0:3, :, :]
        event_tensor_chw = tensor_6ch_chw[3:6, :, :]
        
        rgb_frame_for_model = rgb_tensor_chw.unsqueeze(0).to(device)
        event_frame_for_model = event_tensor_chw.unsqueeze(0).to(device)
        
        with torch.inference_mode():
            # module.forward 返回的是一个元组 (pred_processed, states)
            # pred_processed 是一个列表，长度为batch_size，每个元素可能是 Tensor 或 None
            pred_processed, pre_state = module.forward(event_frame_for_model, rgb_frame_for_model, pre_state)

        # vvvvvvvvvv 【【【【 唯一的、最终的修正 】】】】 vvvvvvvvvv
        # 健壮地处理模型输出
        # 1. 检查 pred_processed 是否为 None (虽然不太可能，但保险起见)
        if pred_processed is None:
            results = []
        else:
            # 2. 从列表中取出第一个（也是唯一一个）结果
            #    因为我们的 batch_size 是 1
            results_for_image = pred_processed[0]
            
            # 3. 检查这个结果是否为 None，如果是，则视为空列表
            if results_for_image is None:
                results = []
            else:
                results = results_for_image
        # ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
        
        single_frame_shown = rgb_tensor_chw.permute(1, 2, 0).cpu().numpy().astype(np.uint8).copy()
        single_frame_shown = cv2.cvtColor(single_frame_shown, cv2.COLOR_BGR2RGB)
        height, width, _ = single_frame_shown.shape
        
        if len(results) > 0:
            for each_bbox in results:
                x1, y1, x2, y2 = map(int, each_bbox[0:4])
                confidence = round(float(each_bbox[4]), 2)
                if abs(y1 - y2) * abs(x1 - x2) < 200: continue
                thickness = 2
                cv2.rectangle(single_frame_shown, (x1, y1), (x2, y2), bbox_color, thickness)
                cv2.putText(single_frame_shown, str(confidence), (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, bbox_color, thickness)
        
        output_file_path = os.path.join(images_out_put_dir, f'{os.path.splitext(tiff_filename)[0]}.png')
        cv2.imwrite(output_file_path, single_frame_shown)

    print("所有帧处理完毕，开始合成为视频...")
    # 对输出的png也进行字母排序
    images_for_video = sorted([img for img in os.listdir(images_out_put_dir) if img.endswith(".png")])
    
    video_name = os.path.join(video_out_put_dir, 'output_video.avi')
    fps = 25
    frame_size = (width, height)
    fourcc = cv2.VideoWriter_fourcc(*'XVID')
    video_writer = cv2.VideoWriter(video_name, fourcc, fps, frame_size)

    for image in images_for_video:
        image_path = os.path.join(images_out_put_dir, image)
        frame = cv2.imread(image_path)
        video_writer.write(frame)

    video_writer.release()
    print(f'成功保存视频: {video_name}')

if __name__ == '__main__':
    main()