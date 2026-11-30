"""Run a short chronological batch on an external case, using default dispatch."""
import argparse

import torch

from powerflow_torch_environment import MicrogridEnv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float64")
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--scenarios", type=int, default=4)
    parser.add_argument("--steps", type=int, default=3)
    args = parser.parse_args()
    env = MicrogridEnv(args.case, num_envs=args.scenarios, device=args.device, dtype=getattr(torch, args.dtype))
    starts = [args.start + lane for lane in range(args.scenarios)]
    env.reset(start_step=starts, episode_steps=args.steps)
    for _ in range(args.steps):
        state, reward, terminated, truncated, info = env.step()
        print("Index", state.index.tolist(), "reward", reward.tolist(),
              "terminated", terminated.tolist(), "failed", truncated.tolist(),
              "residual pu", info["residual_pu"].tolist())


if __name__ == "__main__":
    main()
