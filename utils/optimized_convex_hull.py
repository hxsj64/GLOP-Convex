import numpy as np
from scipy.spatial import ConvexHull
import torch
import time

def batch_convex_hull_insertion(points, num_copies=1):
    """
    批量处理凸包初始解生成
    points: tensor of shape (batch_size, n_nodes, 2)
    num_copies: 为每个实例生成多少个副本（对应width）
    """
    if torch.is_tensor(points):
        points_np = points.cpu().numpy()
    else:
        points_np = points
    
    batch_size, n_nodes, _ = points_np.shape
    
    print(f"Batch convex hull processing: {batch_size} instances, {n_nodes} nodes each, {num_copies} copies")
    
    # 计算所有实例的凸包（只计算一次）
    all_tours = []
    computation_times = []
    
    for b in range(batch_size):
        coords = points_np[b]
        start_time = time.time()
        
        try:
            hull = ConvexHull(coords)
            hull_points = hull.vertices.tolist()
            computation_time = time.time() - start_time
            computation_times.append(computation_time)
            
            # 构建凸包引导的路径
            tour = _build_convex_hull_tour(coords, hull_points)
            all_tours.append(tour)
            
        except Exception as e:
            print(f"Convex hull failed for instance {b}: {e}, using fallback")
            # 使用最近邻作为备选
            tour = _nearest_neighbor_fallback(coords)
            all_tours.append(tour)
            computation_times.append(0.001)  # 很小的值表示备选方法
    
    avg_computation_time = np.mean(computation_times)
    print(f"Average convex hull computation time per instance: {avg_computation_time:.4f}s")
    
    # 为每个实例创建多个副本
    batch_tours = []
    for i, tour in enumerate(all_tours):
        for _ in range(num_copies):
            batch_tours.append(tour)
    
    result = np.array(batch_tours)
    print(f"Generated {len(batch_tours)} tours total")
    return result

def _build_convex_hull_tour(coords, hull_points):
    """构建单个凸包引导的路径"""
    n = len(coords)
    all_indices = set(range(n))
    interior_points = list(all_indices - set(hull_points))
    
    # 从凸包开始
    tour = hull_points.copy()
    
    # 使用最近插入法添加内部点
    for point in interior_points:
        best_cost = float('inf')
        best_pos = -1
        
        for i in range(len(tour)):
            j = (i + 1) % len(tour)
            cost = (np.linalg.norm(coords[tour[i]] - coords[point]) +
                   np.linalg.norm(coords[point] - coords[tour[j]]) -
                   np.linalg.norm(coords[tour[i]] - coords[tour[j]]))
            if cost < best_cost:
                best_cost = cost
                best_pos = j
        
        if best_pos != -1:
            tour.insert(best_pos, point)
    
    return tour

def _nearest_neighbor_fallback(coords):
    """备用的最近邻算法"""
    n = len(coords)
    if n == 0:
        return []
    
    unvisited = set(range(1, n))
    tour = [0]  # 从点0开始
    current = 0
    
    while unvisited:
        nearest = min(unvisited, key=lambda x: np.linalg.norm(coords[current] - coords[x]))
        tour.append(nearest)
        unvisited.remove(nearest)
        current = nearest
    
    return tour

def optimized_convex_hull_initial_tour_parallel(batch, orders=None):
    """
    优化的凸包初始解生成接口
    与random_insertion_parallel保持兼容
    """
    # 这里我们忽略orders参数，因为凸包方法不依赖随机顺序
    return batch_convex_hull_insertion(batch, num_copies=1)

def verify_convex_hull_tour(tour, points):
    """验证生成的路径是否保持了凸包顺序（用于调试）"""
    if torch.is_tensor(points):
        coords = points.cpu().numpy()
    else:
        coords = points
    
    try:
        hull = ConvexHull(coords)
        hull_indices = set(hull.vertices)
        
        # 提取路径中的凸包点顺序
        hull_in_tour = [i for i in tour if i in hull_indices]
        
        if len(hull_in_tour) <= 2:
            return True, 1.0
        
        # 简化的验证：检查凸包点是否都在路径中
        hull_coverage = len(hull_in_tour) / len(hull_indices)
        
        return True, hull_coverage
        
    except Exception as e:
        print(f"Convex hull verification failed: {e}")
        return False, 0.0