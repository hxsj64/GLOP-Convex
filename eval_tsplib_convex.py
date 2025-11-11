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
from utils.convex_hull_insertion import convex_hull_initial_tour_parallel, verify_convex_hull_order, set_log_file, close_log_file, log_message
import datetime
import os

torch.manual_seed(1)

def eval_tsplib_dataset(dataset_path, opts):
    """专门针对TSPLIB数据集的评估函数"""
    
    # 创建日志文件
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    method_type = "convex" if opts.use_convex_hull else "random"
    log_filename = f"tsplib_{method_type}_{timestamp}.log"
    set_log_file(log_filename)
    
    log_message("=" * 70)
    log_message("TSPLIB EXPERIMENT STARTED")
    log_message("=" * 70)
    log_message(f"Timestamp: {timestamp}")
    log_message(f"Method: {'CONVEX_HULL' if opts.use_convex_hull else 'RANDOM_INSERTION'}")
    log_message(f"Dataset: {dataset_path}")
    
    pp.pprint(vars(opts))

    use_cuda = torch.cuda.is_available() and not opts.no_cuda
    device_id = opts.device_id
    device = torch.device(f"cuda:{device_id}" if use_cuda else "cpu")
    log_message(f'Using device: {device}')

    # 加载revisers
    revisers = []
    revision_lens = opts.revision_lens

    for reviser_size in revision_lens:
        reviser_path = f'pretrained/Reviser-stage2/reviser_{reviser_size}/epoch-299.pt'
        try:
            reviser, _ = load_model(reviser_path, is_local=True)
            revisers.append(reviser)
        except Exception as e:
            log_message(f"Failed to load reviser {reviser_size}: {e}")
            continue
        
    for reviser in revisers:
        reviser.to(device)
        reviser.eval()
        reviser.set_decode_type(opts.decode_strategy)

    # 加载TSPLIB数据集
    dataset = reviser.problem.make_dataset(filename=dataset_path, num_samples=opts.val_size, offset=0)
    results, duration, convex_scores = _eval_tsplib_dataset(dataset, opts, device, revisers)

    # 分析结果
    if results:
        costs, costs_revised, tours = zip(*results)
        
        costs = torch.tensor(costs)
        if any(cost is not None for cost in costs_revised):
            valid_revised = [cost for cost in costs_revised if cost is not None]
            if valid_revised:
                costs_revised_tensor = torch.cat(valid_revised, dim=0)
                
                log_message("=" * 70)
                log_message("TSPLIB EXPERIMENT RESULTS")
                log_message("=" * 70)
                log_message(f"Initial solution type: {'CONVEX_HULL' if opts.use_convex_hull else 'RANDOM_INSERTION'}")
                log_message(f"Dataset: {dataset_path}")
                log_message(f"Number of instances: {len(results)}")
                
                if convex_scores:
                    avg_consistency = np.mean(convex_scores)
                    log_message(f"Average convex hull consistency: {avg_consistency:.4f}")
                
                avg_initial_cost = costs.mean().item()
                avg_revised_cost = costs_revised_tensor.mean().item()
                log_message(f"Average initial cost: {avg_initial_cost:.4f}")
                log_message(f"Average revised cost: {avg_revised_cost:.4f}")
                
                improvement = ((costs.mean() - costs_revised_tensor.mean()) / costs.mean() * 100).item()
                log_message(f"Improvement: {improvement:.2f}%")
                log_message(f"Total duration: {duration:.2f}s")
                log_message("=" * 70)
                
                # 保存结果到文件
                result_file = f"tsplib_results_{'convex' if opts.use_convex_hull else 'random'}_{timestamp}.txt"
                with open(result_file, 'w', encoding='utf-8') as f:
                    f.write(f"Initial solution: {'convex_hull' if opts.use_convex_hull else 'random_insertion'}\n")
                    f.write(f"Dataset: {dataset_path}\n")
                    f.write(f"Instances: {len(results)}\n")
                    f.write(f"Average initial cost: {avg_initial_cost:.4f}\n")
                    f.write(f"Average revised cost: {avg_revised_cost:.4f}\n")
                    f.write(f"Improvement: {improvement:.2f}%\n")
                    f.write(f"Convex hull consistency: {avg_consistency if convex_scores else 0:.4f}\n")
                    f.write(f"Total duration: {duration:.2f}s\n")
                    f.write(f"Timestamp: {timestamp}\n")
                
                log_message(f"Detailed results saved to {result_file}")
    
    log_message("=" * 70)
    log_message("EXPERIMENT COMPLETED")
    log_message("=" * 70)
    
    # 关闭日志文件
    close_log_file()

def _eval_tsplib_dataset(dataset, opts, device, revisers):
    """TSPLIB数据集评估核心逻辑"""
    dataloader = DataLoader(dataset, batch_size=opts.eval_batch_size)
    
    # 修复：添加默认的problem_type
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
        log_message(f'Processing TSP instance {batch_id+1} with {problem_size} nodes')

        with torch.no_grad():
            # 根据问题规模调整参数
            if problem_size <= 100:
                width = max(1, width // 4)

            orders = [torch.randperm(problem_size) for i in range(width)]
            
            start = time.time()
            
            # 选择初始解生成方法
            if opts.use_convex_hull:
                log_message("Using CONVEX HULL initial solution generation")
                pi_batch = [convex_hull_initial_tour_parallel(batch).astype(np.int64)]
                # 验证凸包一致性
                for i in range(len(pi_batch)):
                    score = verify_convex_hull_order(pi_batch[i], batch[0])
                    convex_scores.append(score)
                    log_message(f"Convex hull consistency for instance {batch_id+1}: {score:.4f}")
            else:
                log_message("Using RANDOM INSERTION initial solution generation")
                pi_batch = [random_insertion_parallel(batch, order).astype(np.int64) for order in orders]
                # 基准一致性检查
                for i in range(min(3, len(pi_batch))):
                    score = verify_convex_hull_order(pi_batch[i], batch[0])
                    convex_scores.append(score)
                    log_message(f"Random insertion convex consistency for instance {batch_id+1}: {score:.4f}")
                    
            pi_batch = torch.tensor(pi_batch).reshape(-1, problem_size)
            total_time += time.time() - start

            batch = batch.repeat(pi_batch.shape[0], 1, 1)
            seed = batch.gather(1, pi_batch.unsqueeze(-1).expand_as(batch))
            seed = seed.to(device)

            # 计算初始成本
            cost_ori = (seed[:, 1:] - seed[:, :-1]).norm(p=2, dim=2).sum(1) + (seed[:, 0] - seed[:, -1]).norm(p=2, dim=1)
            cost_ori, _ = cost_ori.reshape(-1, opts.eval_batch_size).min(0)
            avg_cost = cost_ori.mean().item()
            log_message(f'Initial cost for instance {batch_id+1}: {avg_cost:.4f}')

            # 数据增强
            if problem_size <= 100 and not opts.no_aug:
                seed2 = torch.cat((1 - seed[:, :, [0]], seed[:, :, [1]]), dim=2)
                seed3 = torch.cat((seed[:, :, [0]], 1 - seed[:, :, [1]]), dim=2)
                seed4 = torch.cat((1 - seed[:, :, [0]], 1 - seed[:, :, [1]]), dim=2)
                seed = torch.cat((seed, seed2, seed3, seed4), dim=0)
            
            w = seed.shape[0] // opts.eval_batch_size
            log_message(f'Sample width = {w}')

            # 动态配置reviser
            if problem_size < 20:
                _revisers = revisers[3:] if len(revisers) > 3 else revisers
                opts.revision_lens = [10]
                opts.revision_iters = [10]
                log_message("Using reviser configuration for small problems (<20 nodes)")
            elif 20 <= problem_size < 50:
                _revisers = revisers[2:]
                opts.revision_lens = [20, 10]
                opts.revision_iters = [10, 5]
                log_message("Using reviser configuration for medium problems (20-50 nodes)")
            elif 50 <= problem_size < 100:
                _revisers = revisers[1:3] 
                opts.revision_lens = [50, 20]
                opts.revision_iters = [10, 5]
                log_message("Using reviser configuration for medium-large problems (50-100 nodes)")
            elif 100 <= problem_size < 200:
                _revisers = revisers[:3]
                opts.revision_lens = [100, 50, 20]
                opts.revision_iters = [10, 5, 5]
                log_message("Using reviser configuration for large problems (100-200 nodes)")
            else:
                _revisers = revisers[:3]
                opts.revision_lens = [100, 50, 20]
                opts.revision_iters = [10, 10, 5]
                log_message("Using reviser configuration for very large problems (>200 nodes)")

            start = time.time()
            tours, costs_revised = reconnect( 
                get_cost_func=get_cost_func,
                batch=seed,
                opts=opts,
                revisers=_revisers,
            )
            revision_time = time.time() - start
            total_time += revision_time
            
            log_message(f"Revision completed in {revision_time:.2f}s for instance {batch_id+1}")

        if costs_revised is not None:
            log_message(f'Final cost for instance {batch_id+1}: {costs_revised.item():.4f}')
            results.append((avg_cost, costs_revised, tours))
        else:
            log_message(f'No improvement for instance {batch_id+1}')
            results.append((avg_cost, None, tours))

    return results, total_time, convex_scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate GLOP on TSPLIB with convex hull initial solutions")
    
    # 修复：添加problem_type参数
    parser.add_argument("--problem_type", type=str, default="tsp", help="Type of problem (tsp, cvrp, etc.)")
    
    parser.add_argument('--eval_batch_size', type=int, default=1)
    parser.add_argument('--val_size', type=int, default=49) 
    parser.add_argument('--path', type=str, default='data/tsp/tsplib49.pkl')
    parser.add_argument('--width', type=int, default=128)
    parser.add_argument('--decode_strategy', type=str, default='greedy')
    parser.add_argument('--no_prune', action='store_true')
    
    # GLOP参数
    parser.add_argument('--revision_lens', nargs='+', default=[100,50,20,10], type=int)
    parser.add_argument('--revision_iters', nargs='+', default=[20,50,10], type=int)
    parser.add_argument('--no_cuda', action='store_true')
    parser.add_argument("--device_id", type=int, default=0)
    parser.add_argument('--no_progress_bar', action='store_true')
    parser.add_argument('--no_aug', action='store_true')
    
    # 凸包实验参数
    parser.add_argument('--use_convex_hull', action='store_true', 
                       help='Use convex hull guided initial solution')
    
    opts = parser.parse_args()
    
    eval_tsplib_dataset(opts.path, opts)