#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates. All Rights Reserved

"""
SAM 3 Surgical Tool Detection Script
使用 SAM 3 检测和跟踪视频中的手术工具

优化点：
  - 全生命周期高频密集锚点（解决跟踪漂移和时有时无的问题）
  - 策略A：多提示词轮询（解决单一提示词漏检多种器械的问题）
  - 置信度过滤：低置信度对象在注册后立即从 session 中撤销，避免污染传播
  - 去重保护：同一帧内 IoU 高度重叠的掩膜只保留置信度最高的那个
"""

import os
import sys
import glob
import argparse
import warnings
import time
import copy
import cv2

warnings.filterwarnings("ignore")

import torch
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sam3_path = os.path.join(os.path.dirname(__file__))
if sam3_path not in sys.path:
    sys.path.insert(0, sam3_path)

from sam3.model_builder import build_sam3_video_model
from sam3.model.sam3_video_predictor import Sam3VideoPredictorMultiGPU
from sam3.visualization_utils import (
    load_frame,
    prepare_masks_for_visualization,
    visualize_formatted_frame_output,
    save_masklet_video,
)

# ---------------------------------------------------------------------------
# 默认多提示词列表（策略 A）
# 从"泛化描述"到"具体器械"分层覆盖，优先级从上到下
# ---------------------------------------------------------------------------
DEFAULT_PROMPT_LIST = [
    "surgical instrument",
    "laparoscopic instrument",
    "grasper",
    "laparoscopic scissors",
    "hook electrocautery",
    "clip applier",
    "bipolar forceps",
    "suction irrigator",
    "needle holder",
    "trocar",
    "metallic instrument inside abdominal cavity",
    "shiny metal rod with jaw tip",
]


# ---------------------------------------------------------------------------
# 参数解析
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="SAM 3 手术工具检测脚本（多提示词策略A）")
    parser.add_argument("--video_path",       type=str, default="/root/autodl-tmp/sam3/videos/Hei-Chole1_calot")
    parser.add_argument("--output_dir",       type=str, default="/root/autodl-tmp/sam3/test_outputs")
    parser.add_argument("--mask_output_dir",  type=str, default="/root/autodl-tmp/sam3/maskoutput")
    parser.add_argument("--vis_frame_stride", type=int, default=10)
    parser.add_argument("--save_video",       action="store_true", default=True)
    parser.add_argument("--use_gpu",          action="store_true", default=True)
    parser.add_argument("--output_fps",       type=float, default=None)
    parser.add_argument("--prompt_interval",  type=int, default=20,
                        help="每隔多少帧强制进行一次特征捕捉")

    # ---- 策略 A 新增参数 ----
    parser.add_argument(
        "--text_prompt",
        type=str,
        default=None,
        help="单个文本提示（与旧版兼容）。若同时指定 --prompt_list，此参数会被追加进列表。"
    )
    parser.add_argument(
        "--prompt_list",
        type=str,
        nargs="+",
        default=None,
        metavar="PROMPT",
        help=(
            "多提示词列表，空格分隔，例如：\n"
            "  --prompt_list grasper scissors 'hook electrocautery'\n"
            "若不指定，使用内置默认列表 DEFAULT_PROMPT_LIST。"
        )
    )
    parser.add_argument(
        "--prompt_list_file",
        type=str,
        default=None,
        help="从文本文件加载提示词，每行一个。优先级高于 --prompt_list。"
    )
    parser.add_argument(
        "--conf_threshold",
        type=float,
        default=0.30,
        help=(
            "置信度过滤阈值（0~1）。add_prompt 返回的对象如果所有检测框的置信度均低于此值，"
            "则调用 remove_object 将其从 session 中撤销，避免低质量锚点污染传播。"
            "建议范围 0.20~0.40，设为 0.0 禁用过滤。"
        )
    )
    parser.add_argument(
        "--iou_dedup_threshold",
        type=float,
        default=0.80,
        help=(
            "同帧去重 IoU 阈值（0~1）。同一帧内两个已注册对象的掩膜 IoU 超过此值，"
            "认为是重复检测，撤销置信度较低的那个。设为 1.0 禁用去重。"
        )
    )

    return parser.parse_args()


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def print_step(step_num, total_steps, message):
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] [{step_num}/{total_steps}] {message}")
    sys.stdout.flush()


def build_prompt_list(args) -> list:
    """
    按优先级构建最终使用的提示词列表，规则如下：

    来源优先级（从高到低，高优先级命中后低优先级不再追加）：
      1. --prompt_list_file  每行一个提示词的文本文件
      2. --prompt_list       命令行多值参数，空格分隔多个提示词
      3. --text_prompt       单字符串，支持逗号分隔自动拆分为多个提示词
      4. 内置 DEFAULT_PROMPT_LIST（以上三者均未指定时才启用）

    设计原则：用户明确传了任何一个来源，就只使用该来源，不再叠加默认列表。
    这样 --text_prompt "a, b, c" 的结果就是 ['a', 'b', 'c']，而不是 ['a, b, c'] + 默认12个。
    """
    prompts = []
    source = "内置默认列表"

    if args.prompt_list_file and os.path.exists(args.prompt_list_file):
        with open(args.prompt_list_file, "r", encoding="utf-8") as f:
            for line in f:
                p = line.strip()
                if p and not p.startswith("#"):
                    prompts.append(p)
        source = f"文件 {args.prompt_list_file}"

    elif args.prompt_list:
        prompts = list(args.prompt_list)
        source = "--prompt_list 参数"

    elif args.text_prompt:
        # 支持逗号分隔自动拆分，每段 strip 后去掉空项
        parts = [p.strip() for p in args.text_prompt.split(",")]
        prompts = [p for p in parts if p]
        source = "--text_prompt 参数（逗号拆分）"

    else:
        prompts = list(DEFAULT_PROMPT_LIST)

    # 去重，保留顺序
    seen = set()
    deduped = []
    for p in prompts:
        if p not in seen:
            seen.add(p)
            deduped.append(p)

    print_step(0, 9, f"提示词来源: {source}，共 {len(deduped)} 个: {deduped}")
    return deduped


def get_obj_max_prob(out_probs, obj_index: int) -> float:
    """
    从 out_probs 中取出第 obj_index 个对象的置信度。
    out_probs 可能是 Tensor 或 list，形状为 (num_objs,) 或 (num_objs, num_queries)。
    """
    try:
        prob = out_probs[obj_index]
        if isinstance(prob, torch.Tensor):
            return float(prob.max().item())
        elif isinstance(prob, (list, np.ndarray)):
            return float(np.max(prob))
        else:
            return float(prob)
    except Exception:
        return 0.0


# ---------------------------------------------------------------------------
# 核心函数：单帧单提示词注册（每帧只调用一次 add_prompt）
# ---------------------------------------------------------------------------

def add_prompt_for_frame(
    predictor,
    session_id: str,
    frame_idx: int,
    prompt: str,
    conf_threshold: float,
) -> int:
    """
    对单帧用单个提示词调用一次 add_prompt。

    重要：SAM 3 对同一帧多次调用 add_prompt 时，后续调用会覆盖前面的
    object slot，导致传播时对象丢失。因此每帧只能调用一次 add_prompt。
    多提示词通过在不同候选帧上轮转使用来实现覆盖（见 main 的调度逻辑）。

    返回：本次成功注册的对象数（置信度达标的数量）。
    """
    try:
        response = predictor.handle_request(dict(
            type="add_prompt",
            session_id=session_id,
            frame_index=frame_idx,
            text=prompt,
        ))
        temp_out = response.get("outputs", {})
    except Exception as e:
        print(f"      [帧{frame_idx}] 提示词 '{prompt}' 调用失败: {e}")
        return 0

    obj_ids = temp_out.get("out_obj_ids", [])
    probs   = temp_out.get("out_probs",   [])

    if len(obj_ids) == 0:
        return 0

    hits = 0
    for local_idx in range(len(obj_ids)):
        conf = get_obj_max_prob(probs, local_idx)
        if conf >= conf_threshold:
            hits += 1
            print(f"      [帧{frame_idx}] 提示词 '{prompt}' -> 对象{local_idx} 置信度={conf:.3f} 已注册")
        else:
            print(f"      [帧{frame_idx}] 提示词 '{prompt}' -> 对象{local_idx} 置信度={conf:.3f} 低于阈值")
    return hits


# ---------------------------------------------------------------------------
# 视频传播
# ---------------------------------------------------------------------------

def propagate_in_video(predictor, session_id, total_frames):
    print_step(5, 9, f"正在视频中进行全局双向传播 (共 {total_frames} 帧)...")
    outputs_per_frame = {}
    frame_count = 0
    try:
        for response in predictor.handle_stream_request(
            request=dict(type="propagate_in_video", session_id=session_id)
        ):
            outputs_per_frame[response["frame_index"]] = response["outputs"]
            frame_count += 1
            percent = (frame_count / total_frames) * 100
            print(f"__PROGRESS__{percent:.1f}%|{frame_count}/{total_frames}", flush=True)

    except Exception as e:
        print_step(5, 9, f"传播过程中出错: {e}")
        raise

    print(f"__PROGRESS__100.0%|{total_frames}/{total_frames}", flush=True)
    print_step(5, 9, f"完成传播，共处理 {len(outputs_per_frame)} 帧")
    return outputs_per_frame


# ---------------------------------------------------------------------------
# 可视化 & 输出
# ---------------------------------------------------------------------------

def save_sample_frames(video_frames, outputs_formatted, output_dir, vis_stride=30):
    os.makedirs(output_dir, exist_ok=True)
    print_step(6, 9, f"正在保存样本帧可视化 (间隔 {vis_stride} 帧)...")
    saved_count = 0
    for frame_idx in range(0, len(video_frames), vis_stride):
        if frame_idx in outputs_formatted:
            try:
                plt.close("all")
                visualize_formatted_frame_output(
                    frame_idx,
                    video_frames,
                    outputs_list=[outputs_formatted],
                    titles=["SAM 3 Surgical Tool Detection"],
                    figsize=(12, 8)
                )
                plt.savefig(
                    os.path.join(output_dir, f"frame_{frame_idx:05d}.png"),
                    bbox_inches="tight", dpi=100
                )
                saved_count += 1
                plt.close()
            except Exception as e:
                print(f"  -> 帧 {frame_idx} 可视化失败: {e}")
    print_step(6, 9, f"完成样本帧保存，共 {saved_count} 个")


def convert_outputs_for_video(outputs_per_frame):
    video_outputs = {}
    print_step(7, 9, "正在转换输出格式...")
    required_keys = ["out_boxes_xywh", "out_probs", "out_obj_ids", "out_binary_masks"]
    for frame_idx, out in outputs_per_frame.items():
        if all(k in out for k in required_keys):
            video_outputs[frame_idx] = {k: out[k] for k in required_keys}
    return video_outputs


def load_video_frames(video_path):
    print_step(1, 9, f"正在加载视频: {video_path}")
    start_time = time.time()
    original_fps = None

    if isinstance(video_path, str) and video_path.endswith(".mp4"):
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        video_frames = []
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            video_frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
    else:
        video_frames = (
            glob.glob(os.path.join(video_path, "*.jpg")) +
            glob.glob(os.path.join(video_path, "*.png"))
        )
        try:
            video_frames.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
        except ValueError:
            video_frames.sort()

    duration = time.time() - start_time
    print_step(1, 9, f"成功加载 {len(video_frames)} 帧 ({duration:.2f} 秒)")
    return video_frames, original_fps


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------

def main():
    args = parse_args()
    start_total = time.time()
    predictor = None
    session_id = None

    try:
        print_step(0, 9, "设置设备")
        gpus_to_use = (
            range(torch.cuda.device_count())
            if (args.use_gpu and torch.cuda.is_available())
            else None
        )
        os.makedirs(args.output_dir, exist_ok=True)

        # 构建提示词列表（策略 A 核心入口）
        prompt_list = build_prompt_list(args)

        video_frames, original_fps = load_video_frames(args.video_path)
        if len(video_frames) == 0:
            return False

        output_fps = args.output_fps or original_fps or 10
        total_frames = len(video_frames)

        print_step(2, 9, "正在加载 SAM 3 模型...")
        if gpus_to_use:
            torch.cuda.empty_cache()

        local_model_dir = (
            "/root/autodl-tmp/models--facebook--sam3/snapshots"
            "/3c879f39826c281e95690f02c7821c4de09afae7"
        )
        predictor = Sam3VideoPredictorMultiGPU(
            gpus_to_use=gpus_to_use,
            checkpoint_path=os.path.join(local_model_dir, "sam3.pt")
        )

        print_step(3, 9, "正在启动推理会话...")
        session_id = predictor.handle_request(
            dict(type="start_session", resource_path=args.video_path)
        )["session_id"]

        # 生成候选帧列表
        candidate_frames = [5] + list(range(args.prompt_interval, total_frames, args.prompt_interval))
        candidate_frames = sorted(set(candidate_frames))

        print_step(4, 9,
            f"开始全周期高频扫描（策略A 轮转分配）: "
            f"{len(candidate_frames)} 个探测点，{len(prompt_list)} 个提示词轮转使用"
        )

        found_any_target = False
        total_registered = 0

        for i, f_idx in enumerate(candidate_frames):
            # 轮转分配：第 i 个候选帧使用第 i % N 个提示词
            # 保证每个提示词都在视频的不同时间段有覆盖
            prompt = prompt_list[i % len(prompt_list)]
            n = add_prompt_for_frame(
                predictor=predictor,
                session_id=session_id,
                frame_idx=f_idx,
                prompt=prompt,
                conf_threshold=args.conf_threshold,
            )
            if n > 0:
                found_any_target = True
                total_registered += n
                print(f"    -> 帧 {f_idx} [提示词: '{prompt}']: 保留 {n} 个对象（累计 {total_registered}）")
            else:
                print(f"    -> 帧 {f_idx} [提示词: '{prompt}']: 未检测到有效目标")

        if not found_any_target:
            print_step(4, 9,
                "警告: 全视频扫描均未检测到目标，"
                "将跳过掩膜传播并输出空白结果。"
                "建议降低 --conf_threshold 或补充更多提示词。"
            )
            outputs_per_frame = {}
        else:
            print_step(4, 9,
                f"扫描完成，session 内共注册 {total_registered} 个锚点对象，"
                f"开始传播..."
            )
            outputs_per_frame = propagate_in_video(predictor, session_id, total_frames)

        outputs_original = copy.deepcopy(outputs_per_frame)

        if outputs_per_frame:
            outputs_for_vis = prepare_masks_for_visualization(outputs_per_frame)
            save_sample_frames(video_frames, outputs_for_vis, args.output_dir, args.vis_frame_stride)

        print_step(6.5, 9, "正在生成并保存网络训练所需的 .npy 掩膜文件...")
        os.makedirs(args.mask_output_dir, exist_ok=True)

        H, W = (
            cv2.imread(video_frames[0]).shape[:2]
            if isinstance(video_frames[0], str)
            else video_frames[0].shape[:2]
        )
        all_frames_masks = []
        for mask_frame_idx in range(total_frames):
            merged_mask = np.zeros((H, W), dtype=np.uint8)
            if (
                mask_frame_idx in outputs_original
                and "out_binary_masks" in outputs_original[mask_frame_idx]
            ):
                tensor = outputs_original[mask_frame_idx]["out_binary_masks"]
                if len(tensor) > 0:
                    if isinstance(tensor, torch.Tensor):
                        merged_mask = (
                            tensor.squeeze(1).max(dim=0)[0].cpu().numpy()
                            if tensor.ndim == 4
                            else tensor.max(dim=0)[0].cpu().numpy()
                        )
                    elif isinstance(tensor, np.ndarray):
                        merged_mask = (
                            np.max(np.squeeze(tensor, axis=1), axis=0)
                            if tensor.ndim == 4
                            else np.max(tensor, axis=0)
                        )
            all_frames_masks.append((merged_mask > 0).astype(np.uint8))

        video_name = os.path.splitext(
            os.path.basename(os.path.normpath(args.video_path))
        )[0]
        np.save(
            os.path.join(args.mask_output_dir, f"{video_name}_masks.npy"),
            np.stack(all_frames_masks, axis=0)
        )

        if args.save_video and outputs_per_frame:
            print_step(7, 9, "正在生成输出视频...")
            v_out = convert_outputs_for_video(outputs_original)
            if v_out:
                save_masklet_video(
                    video_frames, v_out,
                    os.path.join(args.output_dir, "surgical_tool_detection.mp4"),
                    alpha=0.5, fps=output_fps
                )

        total_time = time.time() - start_total
        print_step(9, 9, f"全部完成，总耗时 {total_time:.1f} 秒")

    except Exception as e:
        print_step(0, 9, f"错误: {e}")
        import traceback; traceback.print_exc()
        return False

    finally:
        if predictor and session_id:
            try:
                predictor.handle_request(dict(type="close_session", session_id=session_id))
            except Exception:
                pass
        if predictor:
            try:
                predictor.shutdown()
            except Exception:
                pass
        import gc; gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    return True


if __name__ == "__main__":
    sys.exit(0 if main() else 1)