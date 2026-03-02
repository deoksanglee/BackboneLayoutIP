import time
import math
import os
import json

class Evaluator:
    def __init__(self, g):
        self.g = g

    def evaluate(self, filename=None, running_time=None):
        flow_direction = self.get_flow_direction()
        # edge_bend = ??
        edge_crossing = self.get_edge_crossing()
        edge_length = self.get_edge_length()
        edge_orthogonality = self.get_edge_orthogonality()

        node_orthogonality_real, height, width = self.get_node_orthogonality(is_real=True)
        node_orthogonality_virtual, height, width = self.get_node_orthogonality(is_real=False)

        balance_degree, left_node_num, right_node_num = self.get_balance_degree()
        
        # running_time = self.get_running_time()

        print('========Evaluation result========')
        print('Upward edges:', flow_direction)
        print('Balance degree: {}, left: {}, right: {}'.format(round(balance_degree, 2), left_node_num, right_node_num))
        print('Edge crossing:', edge_crossing)
        print('Edge length:', round(edge_length, 0))
        print('Edge orthogonality:', round(edge_orthogonality, 2))
        print('Node orthogonality:', round(node_orthogonality_real, 2))

        

        # print('Running time:', running_time)

        if filename:
            with open(filename, 'w') as f:
                output = {
                    'flow_direction': flow_direction,
                    'edge_crossing': edge_crossing,
                    'edge_length': edge_length,
                    'edge_orthgonality': edge_orthogonality,
                    'node_orthgonality_virtual': node_orthogonality_virtual,
                    'node_orthgonality_real': node_orthogonality_real,
                    'width': width,
                    'height': height,
                    'balance_degree': balance_degree,
                    'left_node_num': left_node_num,
                    'right_node_num': right_node_num
                }
                if running_time:
                    output['running_time'] = running_time
                json.dump(output, f)

     # The number of back edges
    def get_flow_direction(self, real_edges=True):
        real_backedges = set()
        
        back_edge_num = 0
        for key, e in self.g.edges.items():
            if e.enode.rank < e.snode.rank:
                back_edge_num += 1
                real_backedges.add(e.org_e.key)

        if real_edges:
            return len(real_backedges)
        else:
            return back_edge_num

    def get_edge_crossing(self):
        return self.g.get_crossing()
        
    def get_edge_length(self, metric='euclidean'):
        total_edge_length = 0
        for key, e in self.g.edges.items():
            snode, enode = self.g.nodes[e.snode.name], self.g.nodes[e.enode.name]
            if metric == 'euclidean':
                total_edge_length += math.dist([snode.rank, snode.order], [enode.rank, enode.order])
            elif metric == 'manhattan':
                total_edge_length += abs(enode.rank - snode.rank)

        return total_edge_length

    def get_edge_orthogonality(self):
        deltas = []
        for key, e in self.g.edges.items():
            u = [self.g.nodes[e.snode.name].x - self.g.nodes[e.enode.name].x,
                self.g.nodes[e.snode.name].y - self.g.nodes[e.enode.name].y]
            v = [1, 0]

            dot_product = sum(i*j for i, j in zip(u, v))
            norm_u = math.sqrt(sum(i**2 for i in u))
            norm_v = math.sqrt(sum(i**2 for i in v))
            cos_theta = dot_product / (norm_u * norm_v)
            angle_rad = math.acos(cos_theta)
            angle_deg = math.degrees(angle_rad)

            deltas.append(min([angle_deg, abs(90 - angle_deg), 180 - angle_deg]) / 45)

        return 1 - sum(deltas) / len(self.g.edges)
            
    def get_node_orthogonality(self, is_real=False):
        max_rank = max([n.rank for n in self.g.nodes.values()])
        right_max_order = max([n.order for name, n in self.g.nodes.items()])
        left_max_order = abs(min([n.order for name, n in self.g.nodes.items()]))

        space = max_rank * (left_max_order + right_max_order + 1)
        if not is_real:
            num_nodes = len(self.g.nodes)
        else:
            num_nodes = len([n for n in self.g.nodes.values() if n.is_real])
        
        return num_nodes / space, max_rank, (left_max_order + right_max_order + 1)

    def get_balance_degree(self):
        right_node_num, left_node_num = 0, 0
        for name, n in self.g.nodes.items():
            if n.is_backbone!=True:
                if n.is_right:
                    right_node_num += 1
                else:
                    left_node_num += 1

        return 1 - (abs(left_node_num - right_node_num) / (left_node_num + right_node_num)), left_node_num, right_node_num
        
    def get_running_time(self):
        start_time = time.time()
        self.g.generate_layout()
        end_time = time.time()

        return end_time - start_time
        