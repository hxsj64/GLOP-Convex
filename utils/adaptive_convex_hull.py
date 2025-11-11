import numpy as np
from scipy.spatial import ConvexHull
import random
import torch

class AdaptiveConvexHullOptimizer:
    """
    自适应凸包优化器
    结合凸包有序性和节点自由移动的优化算法
    """
    
    def __init__(self, max_iterations=1000, temperature=0.1, cooling_rate=0.99):
        self.max_iterations = max_iterations
        self.temperature = temperature
        self.cooling_rate = cooling_rate
    
    def optimize(self, points, initial_solution=None):
        """
        主优化函数
        """
        points_np = points.cpu().numpy() if torch.is_tensor(points) else np.array(points)
        n = len(points_np)
        
        # 阶段1: 凸包识别
        hull_indices = ConvexHull(points_np).vertices.tolist()
        hull_cycle = hull_indices + [hull_indices[0]]
        hull_points = set(hull_cycle[:-1])
        
        print(f"凸包点: {hull_indices}")
        
        # 初始解
        if initial_solution is None:
            solution = self.initialize_with_convex_hull(points_np, hull_cycle)
        else:
            solution = initial_solution.copy()
        
        best_solution = solution.copy()
        best_cost = self.calculate_tour_cost(best_solution, points_np)
        
        print(f"初始解: {self.format_solution(best_solution, hull_cycle)}")
        print(f"初始成本: {best_cost:.4f}")
        
        # 阶段2: 迭代优化
        for iteration in range(self.max_iterations):
            current_temp = self.temperature * (self.cooling_rate ** iteration)
            
            # 随机选择优化策略
            strategy_weights = [0.3, 0.3, 0.2, 0.2]  # 策略权重
            strategy = np.random.choice([
                "intra_segment_optimization",
                "cross_segment_move", 
                "segment_boundary_adjustment",
                "global_reshuffle"
            ], p=strategy_weights)
            
            if strategy == "intra_segment_optimization":
                new_solution = self.intra_segment_optimization(solution, points_np, hull_cycle)
            elif strategy == "cross_segment_move":
                new_solution = self.cross_segment_move(solution, points_np, hull_cycle)
            elif strategy == "segment_boundary_adjustment":
                new_solution = self.segment_boundary_adjustment(solution, points_np, hull_cycle)
            else:  # global_reshuffle
                new_solution = self.global_reshuffle(solution, points_np, hull_cycle)
            
            new_cost = self.calculate_tour_cost(new_solution, points_np)
            
            # 模拟退火接受准则
            if new_cost < best_cost:
                best_solution = new_solution
                best_cost = new_cost
                solution = new_solution
                improvement = (best_cost - new_cost) / best_cost * 100
                print(f"迭代 {iteration}: {strategy} -> 接受改进 {improvement:.2f}%")
            elif random.random() < np.exp(-(new_cost - best_cost) / (best_cost * current_temp)):
                solution = new_solution  # 以一定概率接受较差解
                print(f"迭代 {iteration}: {strategy} -> 概率接受")
            else:
                solution = best_solution  # 回退到最佳解
            
            # 每100次迭代输出进度
            if iteration % 100 == 0:
                print(f"进度: {iteration}/{self.max_iterations}, 当前最佳成本: {best_cost:.4f}")
        
        print(f"优化完成! 最终成本: {best_cost:.4f}")
        return best_solution, best_cost
    
    def initialize_with_convex_hull(self, points, hull_cycle):
        """基于凸包的初始解生成"""
        n = len(points)
        hull_points = set(hull_cycle[:-1])
        
        # 初始解：凸包点按顺序排列
        solution = list(hull_points)
        
        # 内部点分配到最近的凸包区间
        interior_points = [i for i in range(n) if i not in hull_points]
        random.shuffle(interior_points)  # 增加多样性
        
        for point in interior_points:
            best_position = self.find_best_insertion_position(solution, point, points)
            solution.insert(best_position, point)
        
        return solution
    
    def cross_segment_move(self, solution, points, hull_cycle):
        """跨段移动：节点在不同凸包区间之间移动"""
        new_solution = solution.copy()
        n = len(points)
        hull_points = set(hull_cycle[:-1])
        
        # 识别内部点
        interior_points = [i for i in range(n) if i not in hull_points]
        if not interior_points:
            return new_solution
        
        # 随机选择要移动的节点
        move_point = random.choice(interior_points)
        
        # 从当前位置移除
        if move_point in new_solution:
            new_solution.remove(move_point)
        
        # 找到新的最佳插入位置（可能在不同的区间）
        best_position = self.find_best_insertion_position(new_solution, move_point, points)
        new_solution.insert(best_position, move_point)
        
        return new_solution
    
    def intra_segment_optimization(self, solution, points, hull_cycle):
        """段内优化：在保持凸包约束下优化单个区间"""
        new_solution = solution.copy()
        
        # 提取各个区间
        segments = self.extract_segments(new_solution, hull_cycle)
        
        # 对每个区间内部进行2-opt优化
        for i, segment in enumerate(segments):
            if len(segment) > 3:  # 只有足够长的区间才需要优化
                optimized_segment = self.two_opt_optimization(segment, points)
                segments[i] = optimized_segment
        
        # 重新组合
        new_solution = self.combine_segments(segments, hull_cycle)
        return new_solution
    
    def segment_boundary_adjustment(self, solution, points, hull_cycle):
        """边界调整：调整区间边界附近的节点分配"""
        new_solution = solution.copy()
        hull_points = set(hull_cycle[:-1])
        
        # 对每个凸包点，检查其前后节点的分配
        improved = False
        for hull_point in hull_points:
            if hull_point not in new_solution:
                continue
            
            idx = new_solution.index(hull_point)
            
            # 检查前一个节点是否可以移动
            if idx > 0 and new_solution[idx-1] not in hull_points:
                candidate = new_solution[idx-1]
                
                # 临时移除并重新插入
                temp_solution = new_solution.copy()
                temp_solution.remove(candidate)
                new_position = self.find_best_insertion_position(temp_solution, candidate, points)
                temp_solution.insert(new_position, candidate)
                
                if self.calculate_tour_cost(temp_solution, points) < self.calculate_tour_cost(new_solution, points):
                    new_solution = temp_solution
                    improved = True
        
        return new_solution
    
    def global_reshuffle(self, solution, points, hull_cycle):
        """全局重排：保持凸包点顺序，完全重新分配内部点"""
        hull_points = set(hull_cycle[:-1])
        
        # 保持凸包点顺序
        new_solution = [p for p in solution if p in hull_points]
        
        # 内部点完全重新分配
        interior_points = [i for i in range(len(points)) if i not in hull_points]
        random.shuffle(interior_points)
        
        for point in interior_points:
            best_position = self.find_best_insertion_position(new_solution, point, points)
            new_solution.insert(best_position, point)
        
        return new_solution
    
    def extract_segments(self, solution, hull_cycle):
        """从解中提取各个凸包区间"""
        segments = []
        hull_points = set(hull_cycle[:-1])
        
        current_segment = []
        for point in solution + [solution[0]]:  # 添加起点形成循环
            if point in hull_points:
                if current_segment:
                    current_segment.append(point)
                    segments.append(current_segment)
                    current_segment = [point]
                else:
                    current_segment = [point]
            else:
                current_segment.append(point)
        
        return segments
    
    def combine_segments(self, segments, hull_cycle):
        """将区间重新组合成完整路径"""
        if not segments:
            return []
        
        # 确保第一个区间以凸包循环的起点开始
        hull_points = set(hull_cycle[:-1])
        combined = segments[0][:-1]  # 去掉重复的终点
        
        for i in range(1, len(segments)):
            combined.extend(segments[i][1:-1])  # 添加内部点，去掉重复的边界点
        
        return combined
    
    def two_opt_optimization(self, segment, points):
        """2-opt优化"""
        improved = True
        best_segment = segment.copy()
        best_cost = self.calculate_segment_cost(segment, points)
        
        while improved:
            improved = False
            for i in range(1, len(segment) - 2):
                for j in range(i + 1, len(segment) - 1):
                    if j - i == 1:  # 相邻边，跳过
                        continue
                    
                    # 尝试2-opt交换
                    new_segment = best_segment[:i] + best_segment[i:j+1][::-1] + best_segment[j+1:]
                    new_cost = self.calculate_segment_cost(new_segment, points)
                    
                    if new_cost < best_cost:
                        best_segment = new_segment
                        best_cost = new_cost
                        improved = True
                        break
                if improved:
                    break
        
        return best_segment
    
    def find_best_insertion_position(self, solution, new_point, points):
        """找到插入新点的最佳位置"""
        best_cost_increase = float('inf')
        best_position = -1
        
        for i in range(len(solution)):
            j = (i + 1) % len(solution)
            cost_increase = self.calculate_insertion_cost(
                solution[i], new_point, solution[j], points
            )
            if cost_increase < best_cost_increase:
                best_cost_increase = cost_increase
                best_position = j
        
        return best_position
    
    def calculate_insertion_cost(self, i, new_point, j, points):
        """计算插入成本"""
        original_dist = np.linalg.norm(points[i] - points[j])
        new_dist1 = np.linalg.norm(points[i] - points[new_point])
        new_dist2 = np.linalg.norm(points[new_point] - points[j])
        return new_dist1 + new_dist2 - original_dist
    
    def calculate_tour_cost(self, tour, points):
        """计算完整路径成本"""
        if len(tour) <= 1:
            return float('inf')
        
        cost = 0
        for i in range(len(tour)):
            j = (i + 1) % len(tour)
            cost += np.linalg.norm(points[tour[i]] - points[tour[j]])
        return cost
    
    def calculate_segment_cost(self, segment, points):
        """计算区间成本"""
        if len(segment) <= 1:
            return 0
        
        cost = 0
        for i in range(len(segment) - 1):
            cost += np.linalg.norm(points[segment[i]] - points[segment[i+1]])
        return cost
    
    def format_solution(self, solution, hull_cycle):
        """格式化显示解的结构"""
        hull_points = set(hull_cycle[:-1])
        segments = self.extract_segments(solution, hull_cycle)
        
        formatted = ""
        for i, segment in enumerate(segments):
            hull_start = segment[0]
            interior_points = segment[1:-1]
            
            formatted += f"{hull_start}[{''.join(str(p) for p in interior_points)}]"
            if i < len(segments) - 1:
                formatted += " → "
        
        return formatted

# 便捷函数
def adaptive_convex_hull_initialization(points, max_iterations=500):
    """
    便捷函数：自适应凸包初始化
    """
    optimizer = AdaptiveConvexHullOptimizer(max_iterations=max_iterations)
    
    if torch.is_tensor(points):
        points_np = points.cpu().numpy()
    else:
        points_np = np.array(points)
    
    # 确保是二维数组
    if points_np.ndim == 1:
        points_np = points_np.reshape(-1, 2)
    
    solution, cost = optimizer.optimize(points_np)
    return np.array([solution])  # 返回形状为 (1, n) 的数组以保持接口一致