"""Post-hoc validation-only sensitivities; no training or checkpoint selection.

Oracle coordinates are deliberately privileged diagnostics, never normal model
results. Inference interventions do not replace matched TRAINED ablations.
"""
import json
from types import MethodType

import torch
import torch.nn.functional as F

from study import (HERE, build_decoder, evaluate, load_model, save_json, write_csv)


def main():
    torch.set_num_threads(4)
    torch.set_float32_matmul_precision("highest")
    model, _ = load_model()
    decoder = build_decoder(model.decoder, "prior", 0)
    checkpoint = torch.load(str(HERE / "prior_seed0/best.pt"), map_location="cpu", weights_only=False)
    decoder.load_state_dict(checkpoint["decoder"], strict=True)
    decoder.eval()
    samples = torch.load(str(HERE / "encoded_cache.pt"), weights_only=False)["splits"]["val"]
    # Supply target coordinates only to the explicit privileged oracle modes.
    state = {"mode": "learned", "batch": None}
    import study
    original_decode = study.decode

    def capture(decoder, batch, variant):
        state["batch"] = batch
        return original_decode(decoder, batch, variant)

    study.decode = capture

    def intervene(self, lane_features, lane_points, agent_xy, lane_batch, agent_batch):
        mode = state["mode"]
        if mode == "zero_weight":
            return agent_xy.new_zeros(len(agent_xy), 1)
        if mode == "constant_half":
            return agent_xy.new_full((len(agent_xy), 1), 0.5)
        if mode in ("oracle_agent_xy", "oracle_agent_and_lane_xy"):
            agent_xy = state["batch"]["agent"].x[:, :2].to(agent_xy)
        if mode == "oracle_agent_and_lane_xy":
            lane_points = state["batch"]["lane"].x.to(lane_points)
        batch_size = int(lane_batch.max()) + 1
        raster = self.rasterize(lane_features, lane_points, lane_batch, batch_size)
        features = self.shallow(raster) + F.interpolate(self.deep(raster), size=(self.size, self.size),
                                                       mode="bilinear", align_corners=False)
        prior = torch.sigmoid(self.prior_conv(features.mean(dim=1, keepdim=True)))
        if mode == "mismatched_map":
            assert batch_size > 1
            prior = prior.roll(1, dims=0)
        sampled = []
        for scene in range(batch_size):
            xy = agent_xy[agent_batch == scene].detach()
            sampled.append(F.grid_sample(prior[scene:scene+1], xy[None, :, None],
                                          align_corners=True, padding_mode="zeros", mode="bilinear")[0, 0, :, 0])
        return torch.cat(sampled)[:, None]

    for block in decoder.decoder_transformer_blocks:
        block.prior.forward = MethodType(intervene, block.prior)
    cases = []
    for mode in ("learned", "zero_weight", "constant_half", "mismatched_map", "oracle_agent_xy", "oracle_agent_and_lane_xy"):
        state["mode"] = mode
        metrics, rows = evaluate(decoder, samples, "prior", 4)
        save_json(HERE / f"diagnostic_{mode}.json", metrics)
        write_csv(HERE / f"diagnostic_{mode}_scenes.csv", rows)
        cases.append({"mode": mode, **metrics})
        print(mode, json.dumps(metrics), flush=True)
    save_json(HERE / "validation_diagnostics.json", {"seed": 0, "n_validation_scenes": len(samples),
              "new_training": False, "test_set_used": False,
              "warning": "Oracle modes use target coordinates for diagnosis only. These are inference sensitivities, not separately trained ablation models.",
              "cases": cases})
    lines = ["# 验证集事后诊断", "", "仅使用128个验证场景、seed=0现有最优模型，不训练、不选择新检查点、不使用测试集。",
             "真实坐标模式仅用于诊断，不属于可部署模型结果。零权重/常数/错配均为推理时干预，不能替代独立训练的消融。", "",
             "| 条件 | 位置误差（m） | 朝向误差（度） | 速度误差（m/s） | 到中心线距离（m） |", "|---|---:|---:|---:|---:|"]
    labels = {"learned": "学习到的地图先验", "zero_weight": "先验权重置0", "constant_half": "先验权重固定0.5",
              "mismatched_map": "地图先验在批内错配", "oracle_agent_xy": "真实车辆/对象坐标查询（仅诊断）",
              "oracle_agent_and_lane_xy": "真实对象与车道坐标（仅诊断）"}
    for c in cases:
        lines.append(f"| {labels[c['mode']]} | {c['vehicle_position_mae_m']:.4f} | {c['vehicle_heading_mae_deg']:.4f} | {c['vehicle_speed_mae_mps']:.4f} | {c['vehicle_centerline_distance_m']:.4f} |")
    (HERE / "DIAGNOSIS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
