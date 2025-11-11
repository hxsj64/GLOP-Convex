import numpy as np
import torch
from scipy.spatial import ConvexHull
from convex_hull_insertion import _split_path_by_hull_points
def advanced_path_fusion(base_tours, target_tours, points, get_cost_func, revisers, opts):
    """
    高级路径融合算法
    允许内部点在凸包区间之间移动，打破初始分割的限制
    """
    fused_tours = []
    fused_costs = []
    
    for i in range(len(base_tours)):
        base_tour = base_tours[i]
        target_tour = target_tours[i] if i < len(target_tours) else base_tours[0]
        point_set = points[i] if len(points.shape) > 2 else points
        
        # 执行融合
        fused_tour = _fuse_single_path(base_tour, target_tour, point_set, get_cost_func, revisers, opts)
        fused_tours.append(fused_tour)
        
        # 计算融合后的成本
        cost = _calculate_tour_cost(fused_tour, point_set)
        fused_costs.append(cost)
    
    return fused_tours, torch.tensor(fused_costs)

def _fuse_single_path(base_tour, target_tour, points, get_cost_func, revisers, opts):
    """
    单条路径的融合
    """
    if torch.is_tensor(points):
        coords = points.cpu().numpy()
    else:
        coords = points
        
    # 计算凸包
    try:
        hull = ConvexHull(coords)
        hull_points = set(hull.vertices.tolist())
    except:
        # 凸包计算失败，使用简单交换策略
        hull_points = set()
    
    # 分割路径为区间
    base_intervals = _split_path_by_hull_points(base_tour, hull_points)
    target_intervals = _split_path_by_hull_points(target_tour, hull_points)
    
    print(f"Base has {len(base_intervals)} intervals, Target has {len(target_intervals)} intervals")
    
    # 如果区间数量不匹配，使用基础路径
    if len(base_intervals) != len(target_intervals):
        print("Interval count mismatch, using base tour")
        return base_tour
    
    # 融合每个区间
    fused_intervals = []
    for i in range(len(base_intervals)):
        fused_interval = _fuse_interval_advanced(
            base_intervals[i], target_intervals[i], points, hull_points, get_cost_func, revisers, opts
        )
        fused_intervals.append(fused_interval)
    
    # 合并区间（去除重复的凸包点）
    fused_tour = []
    for i, interval in enumerate(fused_intervals):
        if i == 0:
            fused_tour.extend(interval)
        else:
            # 去除第一个点（与上一个区间的最后一个点重复）
            fused_tour.extend(interval[1:])
    
    # 确保是有效路径
    fused_tour = _validate_tour(fused_tour, len(coords))
    
    return fused_tour

def _fuse_interval_advanced(base_interval, target_interval, points, hull_points, get_cost_func, revisers, opts):
    """
    高级区间融合
    """
    if torch.is_tensor(points):
        coords = points.cpu().numpy()
    else:
        coords = points
        
    # 识别区间中的凸包点
    hull_in_base = [p for p in base_interval if p in hull_points]
    hull_in_target = [p for p in target_interval if p in hull_points]
    
    if not hull_in_base:
        return base_interval
    
    # 区间起点和终点
    start_point = hull_in_base[0]
    end_point = hull_in_base[-1] if len(hull_in_base) > 1 else hull_in_base[0]
    
    # 收集所有可用的内部点
    base_internal = [p for p in base_interval if p not in hull_points]
    target_internal = [p for p in target_interval if p not in hull_points]
    all_internal = list(set(base_internal + target_internal))
    
    print(f"Interval {start_point}-{end_point}: {len(all_internal)} internal points available")
    
    if not all_internal:
        return [start_point, end_point]
    
    # 使用Reviser优化这个区间的内部点顺序
    optimized_internal = _optimize_interval_with_reviser(
        start_point, end_point, all_internal, points, get_cost_func, revisers, opts
    )
    
    return [start_point] + optimized_internal + [end_point]

def _optimize_interval_with_reviser(start_point, end_point, internal_points, points, get_cost_func, revisers, opts):
    """
    使用Reviser优化区间内的点顺序
    """
    if not internal_points:
        return []
    
    # 创建这个区间的子问题
    interval_points = [start_point] + internal_points + [end_point]
    sub_problem = points[interval_points]
    
    # 选择合适规模的reviser
    problem_size = len(interval_points)
    reviser = _select_reviser_for_size(revisers, problem_size)
    
    if reviser is None:
        # 没有合适的reviser，使用简单排序
        return internal_points
    
    # 使用reviser优化这个子问题
    try:
        # 这里需要根据GLOP的实际接口来调用reviser
        # 这是一个简化的示例，实际实现需要根据GLOP的API调整
        optimized_order = _call_reviser(reviser, sub_problem, opts)
        
        # 提取内部点的优化顺序
        # 假设optimized_order是完整的区间路径，我们需要提取内部点的部分
        start_idx = optimized_order.index(start_point)
        end_idx = optimized_order.index(end_point)
        
        if start_idx < end_idx:
            optimized_internal = optimized_order[start_idx+1:end_idx]
        else:
            # 处理循环情况
            optimized_internal = optimized_order[start_idx+1:] + optimized_order[:end_idx]
        
        return optimized_internal
        
    except Exception as e:
        print(f"Reviser optimization failed: {e}")
        return internal_points

def _select_reviser_for_size(revisers, problem_size):
    """根据问题规模选择合适的reviser"""
    for reviser in revisers:
        # 这里需要根据reviser的实际capacity来判断
        # 简化实现：使用第一个可用的reviser
        return revisers[0] if revisers else None
    return None

def _call_reviser(reviser, points, opts):
    """调用reviser进行优化（简化实现）"""
    # 这里需要根据GLOP的实际接口实现
    # 返回优化后的路径顺序
    return list(range(len(points)))

def _calculate_tour_cost(tour, points):
    """计算路径成本"""
    if torch.is_tensor(points):
        coords = points.cpu().numpy()
    else:
        coords = points
        
    total_cost = 0
    for i in range(len(tour)-1):
        total_cost += np.linalg.norm(coords[tour[i]] - coords[tour[i+1]])
    total_cost += np.linalg.norm(coords[tour[-1]] - coords[tour[0]])
    
    return total_cost

def _validate_tour(tour, expected_length):
    """验证路径的有效性"""
    # 检查是否包含所有点
    if len(set(tour)) != expected_length:
        print(f"Tour validation failed: expected {expected_length} unique points, got {len(set(tour))}")
        # 补全缺失的点
        all_points = set(range(expected_length))
        missing_points = all_points - set(tour)
        tour.extend(missing_points)
    
    # 确保起点和终点相同（循环路径）
    if tour[0] != tour[-1]:
        tour.append(tour[0])
    
    return tour