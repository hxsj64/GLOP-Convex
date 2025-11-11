import numpy as np
from scipy.spatial import ConvexHull
import torch

def convex_hull_guided_insertion(points, batch_size=1):
    """
    凸包引导的初始解生成
    """
    batch_tours = []
    
    for b in range(batch_size):
        if torch.is_tensor(points):
            coords = points[b].cpu().numpy()
        else:
            coords = points[b]
            
        n = len(coords)
        
        if n <= 2:
            tour = list(range(n))
            batch_tours.append(tour)
            continue
            
        try:
            # 计算凸包
            hull = ConvexHull(coords)
            hull_points = hull.vertices.tolist()
            
        except Exception as e:
            print(f"Convex hull calculation failed: {e}, using simple order")
            hull_points = list(range(min(10, n)))
        
        # 随机选择起点
        import random
        if len(hull_points) > 0:
            start_index = random.randint(0, len(hull_points)-1)
            hull_points = hull_points[start_index:] + hull_points[:start_index]
        
        # 构建基础凸包环
        tour = hull_points.copy()
        
        # 内部点
        all_indices = set(range(n))
        interior_points = list(all_indices - set(hull_points))
        
        # 插入内部点
        for point_idx in interior_points:
            best_cost = float('inf')
            best_pos = -1
            
            for i in range(len(tour)):
                j = (i + 1) % len(tour)
                cost = (np.linalg.norm(coords[tour[i]] - coords[point_idx]) +
                       np.linalg.norm(coords[point_idx] - coords[tour[j]]) -
                       np.linalg.norm(coords[tour[i]] - coords[tour[j]]))
                if cost < best_cost:
                    best_cost = cost
                    best_pos = j
            
            if best_pos != -1:
                tour.insert(best_pos, point_idx)
        
        batch_tours.append(tour)
    
    return np.array(batch_tours)

def convex_hull_initial_tour_parallel(batch, orders=None):
    """
    与random_insertion_parallel接口兼容的凸包初始解生成
    """
    batch_size = batch.shape[0]
    
    # 生成凸包引导的初始解
    tours = convex_hull_guided_insertion(batch, batch_size)
    
    return tours

def verify_convex_hull_order(tour, points):
    """
    验证凸包顺序一致性
    """
    try:
        if torch.is_tensor(points):
            coords = points.cpu().numpy()
        else:
            coords = points
            
        n = len(coords)
        
        if n < 3:
            return 1.0
            
        # 计算凸包
        hull = ConvexHull(coords)
        hull_indices = hull.vertices.tolist()
        
        if len(hull_indices) <= 2:
            return 1.0
            
        # 提取路径中凸包点的出现顺序
        hull_in_tour = []
        for node in tour:
            if isinstance(node, (np.integer, int)) and node in hull_indices:
                hull_in_tour.append(node)
        
        if len(hull_in_tour) <= 2:
            return 1.0
            
        # 构建凸包的循环序列
        hull_cycle = hull_indices + [hull_indices[0]]
        
        # 检查相对顺序一致性
        return _check_sequence_order(hull_in_tour, hull_cycle)
        
    except Exception as e:
        print(f"Convex hull verification failed: {e}")
        return 0.0

def _check_sequence_order(path_hull_points, reference_sequence):
    """
    检查路径中凸包点的顺序是否与参考序列一致
    """
    path_hull_points = list(path_hull_points)
    reference_sequence = list(reference_sequence)
    
    if len(path_hull_points) <= 1:
        return 1.0
    
    # 从参考序列中移除不在路径凸包点中的点
    filtered_reference = [p for p in reference_sequence if p in path_hull_points]
    
    # 检查路径凸包点序列是否是过滤后参考序列的子序列
    ref_idx = 0
    match_count = 0
    
    for point in path_hull_points:
        while ref_idx < len(filtered_reference) and filtered_reference[ref_idx] != point:
            ref_idx += 1
        
        if ref_idx < len(filtered_reference) and filtered_reference[ref_idx] == point:
            match_count += 1
            ref_idx += 1
    
    score = match_count / len(path_hull_points) if len(path_hull_points) > 0 else 1.0
    return score