import math
import torch
import argparse
import numpy as np
from tqdm import tqdm
from utils import load_model
from torch.utils.data import DataLoader
import time
from utils.functions import reconnect
from utils.functions import load_problem
import pprint as pp
from utils.insertion import random_insertion_parallel
from utils.adaptive_convex_hull import adaptive_convex_hull_initialization
from utils.convex_hull_insertion import verify_convex_hull_order

torch.manual_seed(1)

def eval_adaptive_dataset(dataset_path, opts):
    """自适应凸包GLOP评估"""
    pp.pprint(vars(opts))

    use_cuda = torch.cuda.is_available() and not opts.no_cuda
    device_id = opts.device_id
    device = torch.device(f"cuda:{device_id}" if use_cuda else "cpu")
    print('Using device:', device)

    # 加载revisers
    revisers = []
    revision_lens = opts.revision_lens

    for reviser_size in revision_lens:
        reviser_path = f'pretrained/Reviser-stage2/reviser_{reviser_size}/epoch-299.pt'
        try:
            reviser, _ = load_model(reviser_path, is_local=True)
            revisers.append(reviser)
        except Exception as e:
            print(f"Failed to load reviser {reviser_size}: {e}")
            continue
        
    for reviser in revisers:
        reviser.to(device)
        reviser.eval()
        reviser.set_decode_type(opts.decode_strategy)

    # 加载数据集
    dataset = reviser.problem.make_dataset(filename=dataset_path, num_samples=opts.val_size, offset=0)
    results, duration, convex_scores = _eval_adaptive_dataset(dataset, opts, device, revisers)

    # 分析结果
    if results:
        costs, costs_revised, tours = zip(*results)
        
        costs = torch.tensor(costs)
        if any(cost is not None for cost in costs_revised):
            valid_revised = [cost for cost in costs_revised if cost is not None]
            if valid_revised:
                costs_revised_tensor = torch.cat(valid_revised, dim=0)
                
                print("=" * 70)
                print("ADAPTIVE CONVEX HULL GLOP RESULTS")
                print("=" * 70)
                print("Initial solution method: ADAPTIVE_CONVEX_HULL")
                print("Dataset:", dataset_path)
                print("Number of instances:", len(results))
                
                if convex_scores:
                    print("Average convex hull consistency: {:.4f}".format(np.mean(convex_scores)))
                
                print("Average initial cost: {:.4f}".format(costs.mean().item()))
                print("Average revised cost: {:.4f}".format(costs_revised_tensor.mean().item()))
                
                improvement = ((costs.mean() - costs_revised_tensor.mean()) / costs.mean() * 100).item()
                print("Improvement: {:.2f}%".format(improvement))
                print("Total duration: {:.2f}s".format(duration))
                print("=" * 70)
                
                # 保存结果
                result_file = f"adaptive_convex_hull_results.txt"
                with open(result_file, 'w') as f:
                    f.write("Method: adaptive_convex_hull\n")
                    f.write(f"Dataset: {dataset_path}\n")
                    f.write(f"Instances: {len(results)}\n")
                    f.write(f"Average initial cost: {costs.mean().item():.4f}\n")
                    f.write(f"Average revised cost: {costs_revised_tensor.mean().item():.4f}\n")
                    f.write(f"Improvement: {improvement:.2f}%\n")
                    f.write(f"Convex hull consistency: {np.mean(convex_scores) if convex_scores else 0:.4f}\n")
                
                print(f"Results saved to {result_file}")

def _eval_adaptive_dataset(dataset, opts, device, revisers):
    """自适应凸包评估核心逻辑"""
    dataloader = DataLoader(dataset, batch_size=opts.eval_batch_size)
    
    if not hasattr(opts, 'problem_type'):
        opts.problem_type = 'tsp'
    
    problem = load_problem(opts.problem_type)
    get_cost_func = lambda input, pi: problem.get_costs(input, pi, return_local=True)
    
    results = []
    convex_scores = []
    total_time = 0

    for batch_id, batch in tqdm(enumerate(dataloader), disable=opts.no_progress_bar):
        width = opts.width
        problem_size = batch.shape[1]
        print(f'\nProcessing instance with {problem_size} nodes')

        with torch.no_grad():
            if problem_size <= 100:
                width = max(1, width // 4)

            start = time.time()
            
            # 使用自适应凸包初始化
            print("Generating adaptive convex hull initial solution...")
            pi_batch = adaptive_convex_hull_initialization(
                batch, 
                max_iterations=opts.adaptive_iterations
            )
            
            # 验证凸包一致性
            for i in range(len(pi_batch)):
                score = verify_convex_hull_order(pi_batch[i], batch[0])
                convex_scores.append(score)
                print(f"Adaptive convex hull consistency: {score:.4f}")
                    
            pi_batch = torch.tensor(pi_batch).reshape(-1, problem_size)
            total_time += time.time() - start

            batch = batch.repeat(pi_batch.shape[0], 1, 1)
            seed = batch.gather(1, pi_batch.unsqueeze(-1).expand_as(batch))
            seed = seed.to(device)

            # 计算初始成本
            cost_ori = (seed[:, 1:] - seed[:, :-1]).norm(p=2, dim=2).sum(1) + (seed[:, 0] - seed[:, -1]).norm(p=2, dim=1)
            cost_ori, _ = cost_ori.reshape(-1, opts.eval_batch_size).min(0)
            avg_cost = cost_ori.mean().item()
            print(f'Initial cost: {avg_cost:.4f}')

            # 数据增强
            if problem_size <= 100 and not opts.no_aug:
                seed2 = torch.cat((1 - seed[:, :, [0]], seed[:, :, [1]]), dim=2)
                seed3 = torch.cat((seed[:, :, [0]], 1 - seed[:, :, [1]]), dim=2)
                seed4 = torch.cat((1 - seed[:, :, [0]], 1 - seed[:, :, [1]]), dim=2)
                seed = torch.cat((seed, seed2, seed3, seed4), dim=0)
            
            w = seed.shape[0] // opts.eval_batch_size
            print(f'Sample width = {w}')

            # 动态配置reviser
            if problem_size < 20:
                _revisers = revisers[3:] if len(revisers) > 3 else revisers
                opts.revision_lens = [10]
                opts.revision_iters = [10]
            elif 20 <= problem_size < 50:
                _revisers = revisers[2:]
                opts.revision_lens = [20, 10]
                opts.revision_iters = [10, 5]
            elif 50 <= problem_size < 100:
                _revisers = revisers[1:3] 
                opts.revision_lens = [50, 20]
                opts.revision_iters = [10, 5]
            elif 100 <= problem_size < 200:
                _revisers = revisers[:3]
                opts.revision_lens = [100, 50, 20]
                opts.revision_iters = [10, 5, 5]
            else:
                _revisers = revisers[:3]
                opts.revision_lens = [100, 50, 20]
                opts.revision_iters = [10, 10, 5]

            start = time.time()
            tours, costs_revised = reconnect( 
                get_cost_func=get_cost_func,
                batch=seed,
                opts=opts,
                revisers=_revisers,
            )
            total_time += time.time() - start

        if costs_revised is not None:
            print(f'Final cost: {costs_revised.item():.4f}')
            results.append((avg_cost, costs_revised, tours))
        else:
            results.append((avg_cost, None, tours))

    return results, total_time, convex_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Adaptive Convex Hull GLOP")
    
    parser.add_argument("--problem_type", type=str, default="tsp")
    parser.add_argument('--eval_batch_size', type=int, default=1)
    parser.add_argument('--val_size', type=int, default=49) 
    parser.add_argument('--path', type=str, default='data/tsp/tsplib49.pkl')
    parser.add_argument('--width', type=int, default=1)
    parser.add_argument('--decode_strategy', type=str, default='greedy')
    parser.add_argument('--no_prune', action='store_true')
    
    # GLOP参数
    parser.add_argument('--revision_lens', nargs='+', default=[100,50,20,10], type=int)
    parser.add_argument('--revision_iters', nargs='+', default=[20,50,10], type=int)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument('--no_progress_bar', action='store_true')
    parser.add_argument('--no_aug', action='store_true')
    
    # 自适应凸包参数
    parser.add_argument('--adaptive_iterations', type=int, default=500,
                       help='Number of iterations for adaptive convex hull optimization')
    
    opts = parser.parse_args()
    
    eval_adaptive_dataset(opts.path, opts)