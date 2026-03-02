from collections import defaultdict
from collections import deque
import math
import pulp as pp
import copy
import json
import numpy as np
import gurobipy as gp
from gurobipy import GRB

from Node import Node
from Edge import Edge
from Component import Component
from Partitioner import Partitioner
from Util import *

def weighted_median(values, weights):
    """
    Compute the weighted median of an array of values.
    
    This implementation sorts values and computes the cumulative
    sum of the weights. The weighted median is the smallest value for
    which the cumulative sum is greater than or equal to half of the
    total sum of weights.
    Parameters
    ----------
    values : array-like
        List or array of values on which to calculate the weighted median.
    weights : array-like
        List or array of weights corresponding to the values.
    Returns
    -------
    float
        The weighted median of the input values.
    """
    # Convert input values and weights to numpy arrays
    values = np.array(values)
    weights = np.array(weights)
    
    # Get the indices that would sort the array
    sort_indices = np.argsort(values)
    
    # Sort values and weights according to the sorted indices
    values_sorted = values[sort_indices]
    weights_sorted = weights[sort_indices]  

    # Compute the cumulative sum of the sorted weights
    cumsum = weights_sorted.cumsum()
    
    # Calculate the cutoff as half of the total weight sum
    cutoff = weights_sorted.sum() / 2.
    
    # Return the smallest value for which the cumulative sum is greater
    # than or equal to the cutoff
    return values_sorted[cumsum >= cutoff][0]

class Graph():
    order_width = 200
    rank_height = 150
    node_width = 100
    node_height = 40
    eps = 100

    def __init__(self, nodes, edges, v_r_i=defaultdict(list)):
        self.nodes = nodes
        self.edges = {}
        self.org_edges = {}
        self.node_index = 0
        self.v_r_i = v_r_i
        self.adj_nodes = {}
        self.backbone = None

        for key, e in edges.items():
            snode_name, enode_name = e.snode.name, e.enode.name
            if snode_name in self.nodes.keys() and enode_name in self.nodes.keys():
                e.snode, e.enode = self.nodes[snode_name], self.nodes[enode_name]
                self.edges[key] = e

        self.init_adj_nodes()

        self.set_min_rank()
        self.set_max_rank()
        self.set_max_order(direction='both')
        
        self.rank_size = defaultdict(int)
        
        self.virtual_nodes = []
        
        for name, n in self.nodes.items():
            if not n.is_real:
                self.virtual_nodes.append(n)

    def __sub__(self, other):
        nodes = {name: n for name, n in self.nodes.items() if name not in other.nodes.keys()}
        edges = {key: e for key, e in self.edges.items() if key not in other.edges.keys()}
        
        return Graph(nodes, edges)

    def copy(self):
        g = copy.deepcopy(self)

        for key, e in g.edges.items():
            snode_name, enode_name = e.snode.name, e.enode.name
            if snode_name in g.nodes.keys() and enode_name in g.nodes.keys():
                e.snode, e.enode = g.nodes[snode_name], g.nodes[enode_name]

        return g

    def set_min_rank(self):
        rank_list = [n.rank for name, n in self.nodes.items() if n.rank != None]
        if len(rank_list) > 0: self.min_rank = min(rank_list)
    def set_max_rank(self):
        rank_list = [n.rank for name, n in self.nodes.items() if n.rank != None]
        if len(rank_list) > 0: self.max_rank = max(rank_list)

    def set_max_order(self, direction='both'):
        if direction == 'right':
            try:
                right_max_order = max([n.order for name, n in self.nodes.items() if n.order != None and n.order >= 0])
                self.right_max_order = right_max_order
            except ValueError as e:
                self.right_max_order = 0
        elif direction == 'left':
            try:
                left_max_order = min([n.order for name, n in self.nodes.items() if n.order != None and n.order < 0])
                self.left_max_order = left_max_order
            except ValueError as e:
                self.left_max_order = 0
        else:
            self.set_max_order(direction='right')
            self.set_max_order(direction='left')

    def get_left_right_max(self):
        return self.left_max_order, self.right_max_order

    def set_node_rank(self, name, rank, is_backbone=False):
        # Initial rank setting
        
        if self.nodes[name].rank == None:
            self.nodes[name].rank = rank
            if is_backbone:
                self.v_r_i[rank].insert(0, name)
            else:
                self.v_r_i[rank].append(name)
        # Rank movement
        else:
            if is_backbone:
                self.v_r_i[rank].insert(0, name)
            else:
                self.v_r_i[rank].append(name)
            
            prev_rank = self.nodes[name].rank
            self.v_r_i[prev_rank].remove(name)
            self.nodes[name].rank = rank
        
    def get_graph_from_v_r_i(self, right_v_r_i, left_v_r_i):
        nodes = {}

        for r in right_v_r_i:
            for i, name in enumerate(right_v_r_i[r]):
                nodes[name] = self.nodes[name]
                nodes[name].rank, nodes[name].order = r, i
                
        for r in left_v_r_i:
            for i, name in enumerate(left_v_r_i[r]):
                nodes[name] = self.nodes[name]
                nodes[name].rank, nodes[name].order = r, -len(left_v_r_i[r]) + i
        
        g = Graph(nodes, self.edges)
        g.position_node()
        return g

    @classmethod
    def make_graph(cls, seq_df, filter=100, seq_process_type='type1'):
        seq_df = seq_df.sort_values(by='freq', ascending=False).reset_index()
        seq_df['seq_processed'] = seq_df.apply(lambda x: preprocess_seq(x['seq'], process_type='type1'), axis=1)
        data_range = int(filter / len(seq_df))
        seq_df = seq_df[:data_range] if data_range > 1 else seq_df[:1]

        backbone = []
        nodes = {}
        edges = {}
        v_r_i=defaultdict(list)
        backbone_seq = None

        nodes['Start'] = Node(name='Start', is_real=True)
        nodes['End'] = Node(name='End', is_real=True)
        for n_name in list(set([n_name for seq in seq_df['seq_processed'].tolist() for n_name in seq])):
            nodes[n_name] = Node(name=n_name, is_real=True)

        for i, item in seq_df.iterrows():
            seq, freq = add_se_node(item['seq_processed']), item['freq']
            seq = preprocess_seq(seq, process_type=seq_process_type)
            if i == 0:
                backbone_seq = seq
            for j, n in enumerate(seq[:-1]):
                snode_name, enode_name = seq[j], seq[j + 1]
                snode, enode = nodes[snode_name], nodes[enode_name]
                nodes[snode.name], nodes[enode.name] = snode, enode
                nodes[snode.name].increment_freq(freq)
                nodes[enode.name].increment_freq(freq)
                try: edges[(snode.name, enode.name)].freq += freq
                except KeyError as e:
                    e = Edge(snode, enode, freq)
                    e.set_org_e(e)
                    edges[(snode.name, enode.name)] = e

        return cls(nodes, edges, v_r_i=v_r_i), backbone_seq

    @classmethod
    def generate_layout_with_df(cls, filter=100, our_algorithm=True, only_real_nodes=True, minimize_cross=True, partition=False, sync_component_order=True, position_node=True, spline_drawing=True):
        seq_df = seq_df.sort_values(by='freq', ascending=False).reset_index()
        seq_df['seq_processed'] = seq_df.apply(lambda x: preprocess_seq(x['seq'], process_type=SEQ_PROCESS_TYPE), axis=1)
        DATA_RANGE = int(len(seq_df) * (filter / 100))
        seq_df = seq_df[:DATA_RANGE] if DATA_RANGE > 1 else seq_df[:1]

        g, backbone_seq = cls.make_graph(seq_df)

        if our_algorithm:
            return g.generate_layout(backbone_seq=backbone_seq,
                                             only_real_nodes=False,
                                             partition=True,
                                             minimize_cross=True,
                                             sync_component_order=True,
                                             position_node=True,
                                             spline_drawing=True)
        else:
            sequences = []
            for idx, info in seq_df.iterrows():
                sequences.append({
                    'sequence': add_se_node(info['seq_processed']),
                    'freq': info['freq']
                })
            return g.generate_layout(backbone_seq=backbone_seq,
                                               sequence=sequences,
                                               our_algorithm=False,
                                               minimize_cross=True,
                                               position_node=True,
                                               spline_drawing=True)

    def generate_layout_with_event_log(self, file_path, filter=100, our_algorithm=True, only_real_nodes=True, minimize_cross=True, partition=False, sync_component_order=True, position_node=True, spline_drawing=True):
        SEQ_PROCESS_TYPE = 'type1'
        CASE_ID_COLNAME = 'case:concept:name'
        ACTIVITY_COLNAME = 'concept:name'
        TIMESTAMP_COLNAME = 'time:timestamp'

        df = pm4py.read.read_xes(file_path)
        df = df.sort_values(by=[CASE_ID_COLNAME, TIMESTAMP_COLNAME])
        variation_df = df.groupby(CASE_ID_COLNAME)[ACTIVITY_COLNAME].apply(lambda x: '->'.join(list(x))).reset_index(name='variation')
        variation_freq = variation_df.groupby('variation').count().reset_index()
        variation_freq.columns = ['variation', 'freq']

        output = {
            'case_variants': []
        }

        for idx, item in variation_freq.iterrows():
            output['case_variants'].append({
                'sequence': item['variation'].split('->'),
                'frequency': item['freq']
            })

        d = output['case_variants']
        seq_df = pd.DataFrame({'seq': [e['sequence'] for e in d], 'freq': [e['freq'] for e in d]})

        return self.generate_layout_with_df(filter=filter,
            our_algorithm=our_algorithm,
            only_real_nodes=only_real_nodes,
            minimize_cross=minimize_cross,
            partition=partition,
            sync_component_order=sync_component_order,
            position_node=position_node,
            spline_drawing=spline_drawing)

    def generate_layout(self, backbone_seq,
        sequence=[], 
        only_real_nodes=False,
        minimize_cross=True,
        our_algorithm=True,
        partition=False,
        sync_component_order=True,
        position_node=True,
        spline_drawing=True,
        only_rank_order=False,
        balance='v2'):

        # Our algorithm suggsted
        if our_algorithm:
            if not only_rank_order:
                self.assign_rank_v2(backbone_seq)
            self.backbone = self.set_backbone_v2(backbone_seq)
            self.g_prime = self.make_virtual_graph_v2()
            for key, e in self.g_prime.edges.items():
                e.rank_assigned = True
            self.g_prime.backbone = self.g_prime.get_backbone()
            if partition:
                comps = self.g_prime.get_components()
                if len(comps) == 1:
                    self.g_prime.partition_component(comps[0])
            
            if balance == 'v1':
                self.g_prime.balance_comp_v1()
            elif balance == 'v2':
                self.g_prime.balance_comp_v2()
            elif balance == 'v3':
                self.g_prime.balance_comp_v3(only_real_nodes=only_real_nodes)
            else:
                self.g_prime.balance_comp_v0()

            self.g_prime.set_rank_edge()
            self.g_prime.set_rank_node()

            if minimize_cross: self.g_prime.minimize_cross()
            
            if sync_component_order: self.g_prime.sync_component_order()

            if only_rank_order:
                return self.g_prime

            if position_node:
                self.g_prime.position_node_heuristic_v2(consider_order=sync_component_order)
            else:
                self.g_prime.position_node()
            
            if spline_drawing:
                self.g_prime.spline_drawing(max_fit=False)
            else:
                self.g_prime.naive_drawing()

            return self.g_prime

        # Previous algorithm suggested by Mennes et al.
        else:
            V, freqs = self.get_variation(sequence)
            V, importances = self.sort_by_importance(V, freqs)
            self.assign_rank_v1(V)
            comps = self.get_components()
            
            if partition:
                self.partition_component(comps[0])

            if balance == 'v1':
                self.balance_comp_v1()
            elif balance == 'v2':
                self.balance_comp_v2()
            elif balance == 'v3':
                self.balance_comp_v3(only_real_nodes=only_real_nodes)
            else:
                self.balance_comp_v0()
            

            self.set_rank_edge()
            self.set_rank_node()

            if minimize_cross == True: self.minimize_cross()
            
            if only_rank_order:
                return self

            if position_node:
                self.position_node_heuristic_v1(consider_order=sync_component_order)
            else:
                self.position_node()

            if spline_drawing:
                self.spline_drawing(max_fit=False)
            else:
                self.naive_drawing()
            
            return self      

    def get_org_e(self):
        edges = sorted([e for key, e in self.edges.items()], key=lambda x: x.snode.rank)
        org_edges = {}

        for e in edges:
            org_e = e.org_e
            # Forward edge
            if e.snode.rank < e.enode.rank:
                if org_e.key not in org_edges.keys():
                    org_edges[org_e.key] = [e.snode]
                org_edges[org_e.key].append(e.enode)

            # Backward edge
            elif e.snode.rank > e.enode.rank:
                if org_e.key not in org_edges.keys():
                    org_edges[org_e.key] = [e.enode]
                org_edges[org_e.key].insert(0, e.snode)
            
            else:
                org_edges[org_e.key] = [e.snode, e.enode]

        return org_edges

    def partition_component(self, c, partition_num=3):
        nodes = {n.name: n for n in c.nodes if n.is_real}
        edges = {e.org_e.key: e.org_e for key, e in self.edges.items() if e.org_e.key[0] in nodes.keys() and e.org_e.key[1] in nodes.keys()}

        g = Graph(nodes, edges)

        partitioner = Partitioner(g)
        node_label = partitioner.partition_graph(partition_num=partition_num)

        for (snode, enode), e in self.edges.items():
            if snode in nodes.keys() and enode in nodes.keys() and node_label[snode] != node_label[enode]:
                e.rank_assigned = False


    def assign_order(self):
        # Order assignment for backbone nodes
        for name, n in self.backbone.nodes.items():
            n.order = 0

        # Order assignment for non-backbone nodes
        order_right, order_left = defaultdict(list), defaultdict(list)
        for c in self.components:
            for n in c.nodes:
                if c.is_right():
                    order_right[n.rank].append(n)
                else:
                    order_left[n.rank].append(n)

        order_right = dict(sorted(order_right.items()))
        order_left = dict(sorted(order_left.items()))

        for rank, nodes in order_right.items():
            for i, n in enumerate(nodes):
                n.order = i + 1
        for rank, nodes in order_left.items():
            for i, n in enumerate(nodes):
                n.order = -(i + 1)

        self.order_right = order_right
        self.order_left = order_left

    def set_backbone_v1(self, backbone_v):
        backbone_nodes = {name: n for name, n in self.nodes.items() if n.rank!=None}
        backbone_edges = {}

        backbone_nodes_seq = sorted([n for name, n in self.nodes.items() if n.rank != None], key=lambda x: x.rank)
        for n in backbone_nodes_seq:
            n.set_is_backbone(True)

        for i in range(len(backbone_nodes_seq) - 1):
            key = (backbone_nodes_seq[i].name, backbone_nodes_seq[i+1].name)
            if key in self.edges.keys():
                backbone_edges[key] = self.edges[key]

        return Graph(backbone_nodes, backbone_edges)


    # def set_backbone_v1(self, backbone_v):
    #     backbone_nodes = {}
    #     backbone_edges = {}

    #     backbone_v = [item for item in backbone_v if type(item) is str]

    #     for n_name in backbone_seq:
    #         backbone_nodes[n_name] = self.nodes[n_name]
    #         self.nodes[n_name].set_is_backbone(True)

    #     backbone_nodes_sorted = sorted([{'name': name, 'rank': n.rank} for name, n in self.nodes.items() if n.is_backbone], key=lambda x: x['rank'])

    #     for i in range(len(backbone_nodes_sorted[:-1])):
    #         pre_n, post_n = backbone_nodes_sorted[i]['name'], backbone_nodes_sorted[i+1]['name']
    #         if (pre_n, post_n) in self.edges.keys():
    #             backbone_edges[(pre_n, post_n)] = self.edges[(pre_n, post_n)]
        
    #     # for i in range(len(backbone_seq) - 1):
    #     #     snode_name, enode_name = backbone_seq[i], backbone_seq[i + 1]
    #     #     backbone_edges[(snode_name, enode_name)] = self.edges[(snode_name, enode_name)]

    #     return Graph(backbone_nodes, backbone_edges)
        
    def set_backbone_v2(self, backbone_seq):
        backbone_nodes = {}
        backbone_edges = {}

        for name in self.nodes:
            if name in backbone_seq:
                self.nodes[name].set_is_backbone(True)
            else:
                self.nodes[name].set_is_backbone(False)
            backbone_nodes[name] = self.nodes[name]

        backbone_nodes_sorted = sorted([{'name': name, 'rank': n.rank} for name, n in self.nodes.items() if n.is_backbone], key=lambda x: x['rank'])
        for i in range(len(backbone_nodes_sorted[:-1])):
            pre_n, post_n = backbone_nodes_sorted[i]['name'], backbone_nodes_sorted[i+1]['name']
            if (pre_n, post_n) in self.edges.keys():
                backbone_edges[(pre_n, post_n)] = self.edges[(pre_n, post_n)]
                backbone_edges[(pre_n, post_n)].set_is_backbone(True)

        return Graph(backbone_nodes, backbone_edges)

    def get_backbone(self):
        backbone_nodes = {name: n for name, n in self.nodes.items() if n.is_backbone}
        backbone_edges = {key: e for key, e in self.edges.items() if e.snode.is_backbone and e.enode.is_backbone}

        return Graph(backbone_nodes, backbone_edges)

    def get_rank_size(self, rank):
        if rank not in list(self.rank_size.keys()):
            self.rank_size[rank] = len([name for name, n in self.nodes.items() if n.rank == rank])
            
        return self.rank_size[rank]
        
    def init_adj_nodes(self, directed=False):
        adj_nodes = defaultdict(list)
        
        for key, e in self.edges.items():
            if e.enode.name in self.nodes.keys() and e.snode.name in self.nodes.keys() and e.enode.name not in adj_nodes[e.snode.name]:
                adj_nodes[e.snode.name].append(e.enode.name)
                if not directed and e.snode.name not in adj_nodes[e.enode.name]:
                    adj_nodes[e.enode.name].append(e.snode.name)
        
        self.adj_nodes = adj_nodes
       
    def dfs(self, snode_name, consider_assigned_edge=False):
        visited = []
        need_visited = deque()
        need_visited.append(self.nodes[snode_name])
       
        while need_visited:
            node = need_visited.pop()
     
            if node not in visited:
                visited.append(node)
                ## 인접 노드들을 방문 예정 리스트에 추가
                adj_nodes = [self.nodes[adj_node_name] for adj_node_name in self.adj_nodes[node.name]]
                if consider_assigned_edge:
                    target_adj_nodes = []
                    for adj_n in adj_nodes:
                        if (node.name, adj_n.name) in self.edges.keys() and self.edges[(node.name, adj_n.name)].rank_assigned==True:
                            target_adj_nodes.append(adj_n)
                        elif (adj_n.name, node.name) in self.edges.keys() and self.edges[(adj_n.name, node.name)].rank_assigned==True:
                            target_adj_nodes.append(adj_n)
                else:
                    target_adj_nodes = adj_nodes
                need_visited.extend(target_adj_nodes)
        
        return visited

    def traverse(self, snode_name, num_ranks, consider_assigned_edge=False):
        visited = []
        traverse_rank = defaultdict(list)
        need_visited = deque()
        need_visited.append(self.nodes[snode_name])
        
        pre_node = self.nodes[snode_name]
        while need_visited:
            t_node = need_visited.popleft()
            traverse_rank[t_node.name].append(abs(t_node.rank - pre_node.rank))

            if t_node not in visited:
                visited.append(t_node)
                ## 인접 노드들을 방문 예정 리스트에 추가
                adj_nodes = [self.nodes[adj_n_name] for adj_n_name in self.adj_nodes[t_node.name] if self.nodes[adj_n_name].rank != None and self.nodes[adj_n_name].rank > t_node.rank]
                
                if consider_assigned_edge:
                    target_adj_nodes = []
                    for adj_n in adj_nodes:
                        if (t_node.name, adj_n.name) in self.edges.keys() and self.edges[(t_node.name, adj_n.name)].rank_assigned==True:
                            target_adj_nodes.append(adj_n)
                        elif (adj_n.name, t_node.name) in self.edges.keys() and self.edges[(adj_n.name, t_node.name)].rank_assigned==True:
                            target_adj_nodes.append(adj_n)

                for adj_n in target_adj_nodes:
                    
                    if adj_n not in need_visited:
                        need_visited.append(adj_n)
            pre_node = t_node

        nodes_traversed = [name for name, rank_diffs in traverse_rank.items() if min(rank_diffs) <= num_ranks]
            
        return nodes_traversed

    def get_components(self, exclude_backbone=True, consider_assigned_edge=False):
        if exclude_backbone:
            temp_g = self - self.backbone
        else:
            temp_g = self
            
        components = []
        visited = []
       
        for n_name in temp_g.nodes:
            if n_name not in visited:
                c = Component(temp_g.dfs(n_name, consider_assigned_edge))
                components.append(c)
                visited.extend([n.name for n in c.nodes])
            
        return components

    def balance_comp_v0(self):
        comps = self.get_components(exclude_backbone=True, consider_assigned_edge=True)
        for c in comps:
            c.move_to_left()

        self.components = comps
        self.assign_order()
        self.set_max_order(direction='both')

    def balance_comp_v1(self):
        comps = self.get_components(exclude_backbone=True, consider_assigned_edge=True)
        comps.sort(key=lambda x: x.size(), reverse=True)

        r_node_num, l_node_num = sum(map(len, comps)), 0
        r_l_diff = r_node_num - l_node_num
       
        for c in comps:
            new_r_l_diff = abs((l_node_num + len(c)) - (r_node_num - len(c)))
            if new_r_l_diff < r_l_diff:
                c.move_to_left()
                l_node_num += c.size()
                r_node_num -= c.size()
                r_l_diff = new_r_l_diff
               
        self.components = comps
        self.assign_order()
        self.set_max_order(direction='both')

        print('Left nodes: {}, Right nodes: {}'. format(l_node_num, r_node_num))

    def balance_comp_v2(self):
        comps = self.get_components(exclude_backbone=True, consider_assigned_edge=True)
        comps.sort(key=lambda x: x.size(), reverse=True)

        r_node_num, l_node_num = 0, 0
       
        for c in comps:
            r_l_diff_when_right = abs(l_node_num - (r_node_num + len(c)))
            r_l_diff_when_left = abs((l_node_num + len(c)) - r_node_num)
            
            if r_l_diff_when_right <= r_l_diff_when_left:
                c.move_to_right()
                r_node_num += c.size()
            else:
                c.move_to_left()
                l_node_num += c.size()
               
        self.components = comps
        self.assign_order()
        self.set_max_order(direction='both')
   
    def balance_comp_v3(self, only_real_nodes=True):
        comps = self.get_components(exclude_backbone=True, consider_assigned_edge=True)

        model = pp.LpProblem('balance', pp.LpMinimize)
       
        var_x = []
        for i, c in enumerate(comps):
            var_x.append(pp.LpVariable('x_{}'.format(i), cat='Binary'))
       
        var_y = pp.LpVariable('y', lowBound=0)
       
        model += var_y
        model += var_y - pp.lpSum(c.size(is_real=only_real_nodes)*var_x[i]-c.size(is_real=only_real_nodes)*(1-var_x[i])
                                  for i, c in enumerate(comps)) >= 0
        model += var_y + pp.lpSum(c.size(is_real=only_real_nodes)*var_x[i]-c.size(is_real=only_real_nodes)*(1-var_x[i])
                                  for i, c in enumerate(comps)) >= 0
        
        solver = pp.getSolver('GUROBI_CMD')
        model.solve(solver)

        left_num, right_num = 0, 0
        
        for i in range(len(var_x)):
            if var_x[i].varValue == 0:
                comps[i].move_to_left()
                left_num += comps[i].size(only_real_nodes)
            else:
                comps[i].move_to_right()
                right_num += comps[i].size(only_real_nodes)

        self.components = comps
        self.assign_order()
        self.set_max_order()

        print('Left nodes: {}, Right nodes: {}'. format(left_num, right_num))

    def get_variation(self, S):
        sequences = [i['sequence'] for i in S]
        freqs = [i['freq'] for i in S]
        V = []

        for i in range(len(S)):
            s, freq = sequences[i], freqs[i]
            v = []
            for i in range(len(s)):
                if i != len(s)-1:
                    pre_n, post_n = s[i], s[i+1]
                    v.append(pre_n)
                    v.append((pre_n, post_n))
                else:
                    v.append(post_n)
            V.append(v)
            
        return V, freqs
    
    def sort_by_importance(self, V, freqs):
        seq_imp = []
        for i in range(len(V)):
            v, freq = V[i], freqs[i]
            edge_freq_square_sum = sum([pow(self.edges[item].freq, 2) for item in v if type(item) is tuple])
            seq_imp.append({
                'var': v,
                'imp': edge_freq_square_sum * freq
            })
        seq_imp = sorted(seq_imp, key=lambda x: x['imp'], reverse=True)
        
        return [v['var'] for v in seq_imp], [v['imp'] for v in seq_imp]

    def rank_update_type(self, new_seq):
        update_type = None
        # Type1
        if len(new_seq) == 1 and type(new_seq[0]) is str: update_type = 'Type1'
        # Type2
        elif len(new_seq) == 1 and type(new_seq[0]) is tuple: update_type = 'Type2'
        # Type3
        elif type(new_seq[0]) is str and type(new_seq[-1]) is tuple: update_type = 'Type3'
        # Type4
        elif type(new_seq[0]) is tuple and type(new_seq[-1]) is str: update_type = 'Type4'
        # Type5
        elif type(new_seq[0]) is str and type(new_seq[-1]) is str: update_type = 'Type5'
        # Type6
        elif type(new_seq[0]) is tuple and type(new_seq[-1]) is tuple: update_type = 'Type6'

        return update_type

    def shift_nodes(self, n, m, num_ranks):
        neighbors = self.traverse(m, num_ranks, consider_assigned_edge=True)
        
        for name in neighbors:
            if name != n:
                target_rank = self.nodes[name].rank + num_ranks
                self.set_node_rank(name, target_rank)
        
    def update_rank(self, new_seq):
        def maintain_last(seq):
            new_seq = []
            for i in reversed(range(len(seq))):
                if seq[i] not in new_seq:
                    new_seq.insert(0, seq[i])
            return new_seq
        update_type = self.rank_update_type(new_seq)
        # Type1
        if update_type=='Type1' or update_type=='Type5':
            # 가장 낮은 랭크(i.e., zero)부터 할당
            seq_nodes = maintain_last([item for item in new_seq if type(item) is str])
            for idx, item in enumerate(seq_nodes):
                if type(item) is str:
                    self.set_node_rank(item, idx)
        # Type2
        elif update_type=='Type2':
            (snode, enode) = new_seq[0]
            # Forward edge -> nothing to do
            if self.nodes[snode].rank < self.nodes[enode].rank:
                pass
            # Backward edge
            elif self.nodes[snode].rank > self.nodes[enode].rank:
                snode_comp_idx, enode_comp_idx = None, None
                comps = self.get_components(exclude_backbone=False, consider_assigned_edge=True)
                for idx, c in enumerate(comps):
                    if c.include_node(snode):
                        snode_comp_idx = idx
                    if c.include_node(enode):
                        enode_comp_idx = idx
                # Same component -> do nothing
                if snode_comp_idx == enode_comp_idx:
                    pass
                # Different component -> rank move
                elif snode_comp_idx != enode_comp_idx:
                    snode_rank, enode_rank = self.nodes[snode], self.nodes[enode]
                    offset = snode_rank + 1 - enode_rank
                    for n in comps[enode_comp_idx].nodes:
                        self.set_node_rank(item, self.nodes[n.name].rank + offset)
            # Horizontal edge
            elif self.nodes[snode].rank == self.nodes[enode].rank:
                self.shift_nodes(snode, enode, num_ranks=1)
        # Type3
        elif update_type=='Type3':
            last_node = new_seq[-1][1]
            last_node_rank = self.nodes[last_node].rank
            seq_nodes = maintain_last([item for item in new_seq if type(item) is str])
            for idx, name in enumerate(seq_nodes):
                self.set_node_rank(name, last_node_rank - len(seq_nodes) + idx)
        # Type4    
        elif update_type=='Type4':
            first_node = new_seq[0][0]
            first_node_rank = self.nodes[first_node].rank
            seq_nodes = maintain_last([item for item in new_seq if type(item) is str])
            for idx, name in enumerate(seq_nodes):
                self.set_node_rank(name, first_node_rank + idx + 1)
        # Type6
        elif update_type=='Type6':
            snode, enode = new_seq[0][0], new_seq[-1][1]
            snode_rank, enode_rank = self.nodes[snode].rank, self.nodes[enode].rank
            snode_comp_idx, enode_comp_idx = None, None
            comps = self.get_components(exclude_backbone=False, consider_assigned_edge=True)
            for idx, c in enumerate(comps):
                if c.include_node(snode):
                    snode_comp_idx = idx
                if c.include_node(enode):
                    enode_comp_idx = idx
            seq_nodes = maintain_last([item for item in new_seq if type(item) is str])
            # Different components
            if snode_comp_idx != enode_comp_idx:
                for idx, name in enumerate(seq_nodes):
                    self.set_node_rank(name, snode_rank + 1 + idx)
                for n in comps[enode_comp_idx].nodes:
                    self.set_node_rank(name, self.nodes[n.name].rank + snode_rank + len(seq_nodes) + 1 - enode_rank)
            elif enode_rank >= snode_rank:
                # Enough rank space for sequence nodes
                if enode_rank - snode_rank - 1 >= len(seq_nodes):
                    for idx, name in enumerate(seq_nodes):
                        self.set_node_rank(name, snode_rank + 1 + idx)
                # Not enough rank space for sequence nodes
                else:
                    num_ranks = len(seq_nodes) - (self.nodes[enode].rank - self.nodes[snode].rank) + 1
                    self.shift_nodes(snode, enode, num_ranks=num_ranks)
                    snode_rank = self.nodes[snode].rank
                    for idx, name in enumerate(seq_nodes):
                        self.set_node_rank(name, snode_rank + 1 + idx)
                    
            elif enode_rank < snode_rank:
                if snode_rank - enode_rank - 1 >= len(seq_nodes):
                    for idx, name in enumerate(seq_nodes):
                        self.set_node_rank(name, snode_rank -1 - idx)
                else:
                    num_ranks = len(seq_nodes) - (self.nodes[snode].rank - self.nodes[enode].rank) + 1
                    self.shift_nodes(enode, snode, num_ranks=num_ranks)
                    snode_rank = self.nodes[snode].rank
                    for idx, name in enumerate(seq_nodes):
                        self.set_node_rank(name, snode_rank - 1 - idx)

    def get_new_sequences(self, v, items_explored):
        new_sequences = list()
        new_seq = list()
        for idx, item in enumerate(v):    
            if item not in items_explored:
                new_seq.append(item)
            else:
                if len(new_seq) > 0:
                    new_sequences.append(new_seq)
                    new_seq = list()
            
            if idx == len(v)-1 and len(new_seq) > 0:
                new_sequences.append(new_seq)
        
        return new_sequences
    
    def assign_rank_v1(self, V):        
        items_explored = set()

        for i, v in enumerate(V):

            while True:
                new_sequences = self.get_new_sequences(v, items_explored)

                if len(new_sequences) == 0:
                    break

                new_seq = new_sequences.pop(0)

                # Update the rank using new sequence
                self.update_rank(new_seq)
                items_explored.update(set(new_seq))

                edges_explored = [item for item in new_seq if type(item) is tuple]
                for e in edges_explored:
                    target_edges = [te for key, te in self.edges.items() if te.org_e.key == e]
                    for te in target_edges:
                        self.edges[te.key].rank_assigned = True

                if i == 0:
                    self.backbone = self.set_backbone_v1(v)

                self.make_virtual_graph_v1(consider_assigned_edge=True)

        self.set_max_rank()
        self.set_min_rank()

    def sync_component_order(self):
        N = self.nodes
        comps = self.get_components(exclude_backbone=True, consider_assigned_edge=True)
        org_E = self.get_org_e()
        rank_nodes = {}

        for rank in self.rank_node:
            rank_nodes[rank] = sorted([n for name, n in self.rank_node[rank].items()], key=lambda x: x.order)
        
        m = gp.Model('Order synchronization')
        
        # Decision variables
        var_x = {}
        for name in N:
            var_x[name] = m.addVar(vtype=GRB.INTEGER, name='var_x_{}'.format(name), lb=0)

        var_c_max_order, var_c_min_order = {}, {}
        for i in range(len(comps)):
            name = 'comp_{}'.format(i+1)
            var_c_max_order[name] = m.addVar(vtype=GRB.INTEGER, name=name, lb=0)
            var_c_min_order[name] = m.addVar(vtype=GRB.INTEGER, name=name, lb=0)

        var_oe_max_order, var_oe_min_order = {}, {}
        for key in org_E:
            name = 'oe_{}'.format(key)
            var_oe_max_order[key] = m.addVar(vtype=GRB.INTEGER, name='oe_max_' + '->'.join(key))
            var_oe_min_order[key] = m.addVar(vtype=GRB.INTEGER, name='oe_min_' + '->'.join(key))
        
        # Objective function
        obj1 = gp.quicksum(var_c_max_order['comp_{}'.format(i+1)] - var_c_min_order['comp_{}'.format(i+1)] for i in range(len(comps)))
        obj2 = gp.quicksum(var_oe_max_order[key] - var_oe_min_order[key] for key in org_E)
        obj3 = gp.quicksum(var_c_max_order['comp_{}'.format(i+1)] for i in range(len(comps)))
        m.setObjective(obj1 + obj2 + obj3, GRB.MINIMIZE)
        # m.setObjective(obj1 + obj3, GRB.MINIMIZE)

        # Constraints
        for rank in range(self.max_rank):
            if rank in rank_nodes.keys():
                for i in range(len(rank_nodes[rank]) - 1):
                    pre_n, post_n = rank_nodes[rank][i], rank_nodes[rank][i+1]
                    m.addConstr(var_x[pre_n.name] + 1 <= var_x[post_n.name])

        for i, c in enumerate(comps):
            c_name = 'comp_{}'.format(i+1)
            for n in c.nodes:
                m.addConstr(var_c_max_order[c_name] >= var_x[n.name])
                m.addConstr(var_c_min_order[c_name] <= var_x[n.name])


        for key, oe in org_E.items():
            snode, enode = oe[0], oe[-1]
            if snode.order == 0 and enode.order == 0:
                m.addConstr(var_oe_max_order[key] >= 0)
                m.addConstr(var_oe_min_order[key] <= 0)
            else:
                for n in oe:
                    m.addConstr(var_oe_max_order[key] >= var_x[n.name])
                    m.addConstr(var_oe_min_order[key] <= var_x[n.name])

        backbone_nodes = sorted([n for name, n in self.backbone.nodes.items()], key=lambda x: x.rank)
        for i in range(len(backbone_nodes) - 1):
            pre_n, post_n = backbone_nodes[i], backbone_nodes[i+1]
            m.addConstr(var_x[pre_n.name] == var_x[post_n.name])

        m.optimize()

        for v in m.getVars():
            if 'var_x' in v.varName:
                name = v.varName.replace('var_x_', '')
                self.nodes[name].order = int(v.x)

        self.set_max_order(direction='both')

    def get_start_end_node(self):
        start_node, end_node = None, None
        for n in self.nodes.values():
            if n.is_start:
                start_node = n
            if n.is_end:
                end_node = n
        return start_node, end_node

    def assign_rank_v2(self, backbone_seq=None):
        N, E = self.nodes, self.edges
        start_node, end_node = self.get_start_end_node()

        loop_E = {key: e for key, e in E.items() if (e.enode.name, e.snode.name) in E.keys()}
        not_loop_E = {key: e for key, e in E.items() if key not in loop_E.keys()}

        m = gp.Model('Rank assignment')

        # Decision variable a_i: precedence violation
        var_a = {}
        for key in E:
            var_a[key] = m.addVar(vtype=GRB.INTEGER, name='var_a_{}'.format(key))

        # Decision variable b_i: temporal decision variable
        var_b = {}
        for key in not_loop_E:
            var_b[key] = m.addVar(vtype=GRB.BINARY, name='var_b_{}'.format(key))

        # Decision variable x_i: rank of nodes
        var_x = {}
        for name in N:
            var_x[name] = m.addVar(vtype=GRB.INTEGER, name='var_x_{}'.format(name))
           
        # Decision variable y_i: edge length
        var_y = {}
        for key in E:
            var_y[key] = m.addVar(vtype=GRB.INTEGER, name='var_y_{}'.format(key))
   
        # Decision variable z_i: edge length between nodes in loop
        var_z = {}
        for key in loop_E:
            var_z[key] = m.addVar(vtype=GRB.INTEGER, name='var_z_{}'.format(key))

        # Objective function
        # Minimize a^2 + r_end
        obj1 = gp.quicksum(var_a[key] * var_a[key] for key in E)
        obj2 = var_x[end_node.name]
        m.setObjective(obj1 + obj2, GRB.MINIMIZE)

        # Constraints
        # Constraint #1
        for key in E:
            (snode, enode) = key
            m.addConstr(var_x[snode] - var_x[enode] - var_a[(snode, enode)] <= -1)

        # Constraint #2
        # for key in E:
        #     (snode, enode) = key
        #     m.addConstr(var_y[key] - var_x[snode] + var_x[enode] >= 0)
        #     m.addConstr(var_y[key] + var_x[snode] - var_x[enode] >= 0)
        
        # Constraint #3
        # for key in loop_E:
        #     (snode, enode) = key
        #     m.addConstr(var_z[key] - var_x[snode] + var_x[enode] >= 0)
        #     m.addConstr(var_z[key] + var_x[snode] - var_x[enode] >= 0)
        
        # Constraint #4
        for name in self.nodes:
            if name != start_node.name and name != end_node.name:
                m.addConstr(var_x[name] - (var_x[start_node.name] + 1) >= 0)
                m.addConstr(var_x[name] + 1 - var_x[end_node.name] <= 0)

        # Constraint #5
        backbone_nodes = []
        for i, item in enumerate(backbone_seq):
            if item not in backbone_nodes:
                backbone_nodes.append(item)
        for i in range(len(backbone_nodes[:-1])):
            pre_n_name, post_n_name = backbone_nodes[i], backbone_nodes[i+1]
            m.addConstr(var_x[pre_n_name] + 1 <= var_x[post_n_name])

        # Constraint #6
        eps, M = 1, 3 * len(self.nodes) + 1
        for key in not_loop_E:
            snode, enode = key[0], key[1]
            if (snode not in backbone_nodes) or (enode not in backbone_nodes):
                m.addConstr(var_x[snode] - var_x[enode] + eps - M * var_b[key] <= 0)
                m.addConstr(var_x[snode] - var_x[enode] - eps + M * (1 - var_b[key]) >= 0)

        m.optimize()

        print('Obj: %g' % m.objVal)

        for v in m.getVars():
            if 'var_x' in v.varName:
                name = v.varName.replace('var_x_', '')
                self.nodes[name].rank = int(v.x)

        self.set_min_rank()
        self.set_max_rank()
        
    def make_virtual_graph_v1(self, consider_assigned_edge=False):
        N, E = self.nodes, self.edges
        if consider_assigned_edge:
            E = {key: e for key, e in self.edges.items() if e.rank_assigned==True}
        edges = {}
        del_edge_list = []
        for key, e in E.items():
            rank_diff = int(abs(e.snode.rank - e.enode.rank))

            # If virtual nodes are needed
            if rank_diff > 1:
                downward = 1 if e.enode.rank - e.snode.rank > 0 else -1
                is_backbone=False

                if key in self.backbone.edges.keys():
                    is_backbone=True
                
                temp_vns = []
                for i in range(rank_diff - 1):
                    n = Node(name='vn{}'.format(len(self.virtual_nodes) + i), is_real=False, is_backbone=is_backbone)
                    self.nodes[n.name] = n
                    if is_backbone:
                        self.backbone.nodes[n.name] = n
                    self.set_node_rank(n.name, e.snode.rank + downward * (i + 1), is_backbone=is_backbone)
                    temp_vns.append(n)
                
                org_e = e.org_e
                s_edge, e_edge = Edge(e.snode, temp_vns[0], org_e=org_e, freq=e.freq, rank_assigned=True), Edge(temp_vns[-1], e.enode, org_e=org_e, freq=e.freq, rank_assigned=True)
                self.edges[s_edge.key], self.edges[e_edge.key] = s_edge, e_edge
                if is_backbone:
                    self.backbone.edges[s_edge.key] = s_edge
                    self.backbone.edges[e_edge.key] = e_edge

                for i in range(len(temp_vns) - 1):
                    pre_vn, post_vn = temp_vns[i], temp_vns[i + 1]
                    ve = Edge(pre_vn, post_vn, org_e=org_e, freq=e.freq, rank_assigned=True)
                    self.edges[ve.key] = ve
                    if is_backbone:
                        self.backbone.edges[ve.key] = ve
                    
                self.virtual_nodes.extend(temp_vns)

                del_edge_list.append(key)

        for key in del_edge_list:
            del self.edges[key]
            if key in self.backbone.edges.keys():
                del self.backbone.edges[key]

        self.init_adj_nodes()
            # else:
            #     edges[key] = e
        
        # return Graph(self.nodes, edges, v_r_i=self.v_r_i)
            
    def make_virtual_graph_v2(self):

        N, E = self.nodes, self.edges
        backbone = copy.deepcopy(self.backbone)
        edges = {}

        for key, e in E.items():
            rank_diff = int(abs(e.snode.rank - e.enode.rank))
            # If virtual nodes are needed
            if rank_diff > 1:
                downward = 1 if e.enode.rank - e.snode.rank > 0 else -1
                is_backbone = True if key in self.backbone.edges.keys() else False
                temp_vns = [Node(name='vn{}'.format(len(self.virtual_nodes) + i),
                                 is_real=False,
                                 is_backbone=is_backbone,
                                 rank=e.snode.rank + downward * (i + 1))
                            for i in range(rank_diff - 1)]
                edges[(e.snode.name, temp_vns[0].name)] = Edge(e.snode, temp_vns[0], org_e=e, freq=e.freq)
                edges[(temp_vns[-1].name, e.enode.name)] = Edge(temp_vns[-1], e.enode, org_e=e, freq=e.freq)

                for i in range(len(temp_vns) - 1):
                    pre_vn, post_vn = temp_vns[i], temp_vns[i + 1]
                    edges[(pre_vn.name, post_vn.name)] = Edge(pre_vn, post_vn, org_e=e, freq=e.freq)

                self.virtual_nodes.extend(temp_vns)

            else:
                edges[key] = e
            
        self.nodes.update({v.name: v for v in self.virtual_nodes})
        
        return Graph(self.nodes, edges)

    # def make_virtual_graph_v2_horizontal(self):
    #     target_E = {key: e for key, e in self.edges.items() if e.snode.rank == e.enode.rank}

    #     for key, e in target_E.edges.items():
    #         order_diff = int(abs(e.snode.order - e.enode.order))

    #         if order_diff > 1:
    #             rightward = 1 if e.enode.order > e.snode.order else -1
    #             temp_vns = []
    #             for i in range(order_diff - 1):
    #                 temp_vns.append(Node(name='vn{}'.format(len(self.virtual_nodes) + i), is_real=False, is_backbone=False, rank=e.snode.rank))

                    

    def find_orphan_nodes(self):
        reachable_nodes = self.dfs('Start')
        return list(set(self.nodes) - set(reachable_nodes))
    
    def filter(self, value):
        filter_ratio = int(len(self.edges) * value / 100)
        edges_filtered = [e for key, e in self.edges.items()].sort(lambda x: x.freq)[:filter_ratio]
        edges_filtered = {e.key: e for e in edges_filtered}

        temp_g = Graph(None, edges_filtered)    
        filtered_g = self - temp_g
        orphan_nodes = filtered_g.find_orphan_nodes()

        for n in orphan_nodes:
            del filtered_g.nodes[n.name]

        filtered_g.init_adj_nodes()
        
        return filtered_g

    # def init_order(self):
    #     v_r_i = {}
        
    def init_order(self):
        right_v_r_i = defaultdict(dict)
        left_v_r_i = defaultdict(dict)
        
        # Backbone node cross order is zero
        for name, n in self.backbone.nodes.items():
            right_v_r_i[n.rank][name] = 0

        # Non backbone node cross order initialization
        g_without_bb = self - self.backbone
        
        for name, n in g_without_bb.nodes.items():
            val = round(n.order / self.get_rank_size(n.rank), 5)
            if n.is_right == True:
                right_v_r_i[n.rank][name] = val
            else:
                left_v_r_i[n.rank][name] = val
        
        for r in right_v_r_i:
            right_v_r_i[r] = dict(sorted(right_v_r_i[r].items(), key=lambda x: x[1]))
        for r in left_v_r_i:
            left_v_r_i[r] = dict(sorted(left_v_r_i[r].items(), key=lambda x: x[1]))
            
        right_v_r_i = dict(sorted(right_v_r_i.items(), key=lambda x: x[0]))
        left_v_r_i = dict(sorted(left_v_r_i.items(), key=lambda x: x[0]))
        
        return self.get_graph_from_v_r_i(right_v_r_i, left_v_r_i), right_v_r_i, left_v_r_i
        
    def wmedian(self, right_v_r_i, left_v_r_i, iter, downward=True):
        if iter % 2 == 0:
            if downward:
                for r in range(1, self.max_rank):
                    if r in right_v_r_i.keys():
                        for name in right_v_r_i[r]:
                            right_v_r_i[r][name] = self.median_value(name, r-1)
                        right_v_r_i[r] = dict(sorted(right_v_r_i[r].items(), key=lambda x: x[1]))
                    if r in left_v_r_i.keys():
                        for name in left_v_r_i[r]:
                            left_v_r_i[r][name] = self.median_value(name, r-1)
                        left_v_r_i[r] = dict(sorted(left_v_r_i[r].items(), key=lambda x: x[1]))
            else:
                for r in range(1, self.max_rank):
                    if r in right_v_r_i.keys():
                        for name in right_v_r_i[r]:
                            right_v_r_i[r][name] = self.median_value(name, r+1)
                        right_v_r_i[r] = dict(sorted(right_v_r_i[r].items(), key=lambda x: x[1]))
                    if r in left_v_r_i.keys():
                        for name in left_v_r_i[r]:
                            left_v_r_i[r][name] = self.median_value(name, r+1)
                        left_v_r_i[r] = dict(sorted(left_v_r_i[r].items(), key=lambda x: x[1]))
        
        return self.get_graph_from_v_r_i(right_v_r_i, left_v_r_i)

    def median_value(self, name, adj_rank):
        if self.nodes[name].is_backbone:
            return 0
            
        P = sorted([self.nodes[n_name].order for n_name in self.adj_nodes[name] if self.nodes[n_name].rank == adj_rank])
        m = int(len(P) / 2)
        eps = 0.0001
        if len(P) == 0:
            if self.nodes[name].is_right:
                return 1+eps
            else:
                return -1-eps
        elif len(P) % 2 == 1:
            return P[m]
        elif len(P) == 2:
            return (P[0] + P[1]) / 2
        else:
            left = P[m-1] - P[0]
            right = P[len(P)-1] - P[m]
            return (P[m-1]*right + P[m]*left) / (left + right)

    def swap_nodes(self, n1_name, n2_name):
        temp_rank = self.nodes[n1_name].rank
        temp_order = self.nodes[n1_name].order
        temp_x = self.nodes[n1_name].x
        temp_y = self.nodes[n1_name].y
        
        self.nodes[n1_name].rank = self.nodes[n2_name].rank
        self.nodes[n1_name].order = self.nodes[n2_name].order
        self.nodes[n1_name].x = self.nodes[n2_name].x
        self.nodes[n1_name].y = self.nodes[n2_name].y

        self.nodes[n2_name].rank = temp_rank
        self.nodes[n2_name].order = temp_order
        self.nodes[n2_name].x = temp_x
        self.nodes[n2_name].y = temp_y
        
    def transpose(self, g, v_r_i, downward=True):
        improved = True
        
        while improved:
            improved = False
            for r in range(self.max_rank):
                try:
                    v_r_i[r]
                    node_names = list(v_r_i[r].keys())
                    for i in range(len(node_names) - 1):
                        if not self.nodes[node_names[i]].is_backbone and not self.nodes[node_names[i+1]].is_backbone:
                            v, w = node_names[i], node_names[i+1]
                            g_prime = g.copy()

                            g_prime.swap_nodes(v, w)    
                            
                            target_rank = r-1 if downward else r+1
                            cross_after = g_prime.get_two_rank_crossing(target_rank, r)
                            cross_before = g.get_two_rank_crossing(target_rank, r)

                            
                            if cross_after < cross_before:
                                improved = True    
                                g = g_prime
                                v_value, w_value = v_r_i[r][v], v_r_i[r][w]
                                v_r_i[r][v], v_r_i[r][w] = w_value, v_value
                except Exception as e:
                    pass
        
        return g

    def get_two_rank_crossing(self, pre_rank, cur_rank):
        # target_nodes = {name: n for name, n in self.nodes.items() if n.rank == pre_rank or n.rank == cur_rank}
        target_nodes = self.rank_node[pre_rank].update(self.rank_node[cur_rank])
        target_edges = self.rank_edge['{}->{}'.format(pre_rank, cur_rank)].update(
            self.rank_edge['{}->{}'.format(cur_rank, pre_rank)]).update(
            self.rank_edge['{}->{}'.format(cur_rank, cur_rank)]).update(
            self.rank_edge['{}->{}'.format(pre_rank, pre_rank)])

        g = Graph(target_nodes, target_edges)
        return g.get_crossing()

    def get_crossing(self, consider_horizontal_edge=True, verbose=False):
        new_edges = {}
        for key, e in self.edges.items():
            if e.snode.rank == e.enode.rank and abs(e.snode.order - e.enode.order) > 1:
                tick = 0.5 * self.rank_height / max(self.right_max_order, abs(self.left_max_order))
                n = Node(name='vn{}'.format(len(self.virtual_nodes) + 1), is_real=False, is_backbone=False)
                self.virtual_nodes.append(n)
                n.x = (e.snode.x + e.enode.x) / 2 - 0.5
                order_diff = abs(e.snode.order - e.enode.order)
                if e.snode.order < e.enode.order:
                    n.y = e.snode.y - tick * order_diff
                    n.rank = e.snode.rank - 1
                else:
                    n.y = e.snode.y + tick * order_diff
                    n.rank = e.enode.rank + 1
                e1 = Edge(snode=e.snode, enode=n, org_e=e.org_e)
                e2 = Edge(snode=n, enode=e.enode, org_e=e.org_e)
                new_edges[e1.key] = e1
                new_edges[e2.key] = e2
            else:
                new_edges[key] = e

        crossing = 0
        edge_crossed = []
        for key1, e1 in new_edges.items():
            for key2, e2 in new_edges.items():
                min_e1_rank = min(e1.snode.rank, e1.enode.rank)
                min_e2_rank = min(e2.snode.rank, e2.enode.rank)
                min_e1_order, max_e1_order = min(e1.snode.x, e1.enode.x), max(e1.snode.x, e1.enode.x)
                min_e2_order, max_e2_order = min(e2.snode.x, e2.enode.x), max(e2.snode.x, e2.enode.x)
                if min_e1_rank == min_e2_rank and key1 != key2 and e1.is_intersect(e2):
                    crossing += 1
                    if verbose and (e2.org_e.key, e1.org_e.key) not in edge_crossed:
                        edge_crossed.append((e1.org_e.key, e2.org_e.key))
        
        if verbose:
            print(edge_crossed)

        return int(crossing / 2)
    
    def set_rank_edge(self):
        rank_edge = defaultdict(dict)
        for key, e in self.edges.items():
            pre_rank, cur_rank = e.snode.rank, e.enode.rank
            rank_edge['{}->{}'.format(pre_rank, cur_rank)][e.key] = e
        self.rank_edge = rank_edge

    def set_rank_node(self):
        rank_node = defaultdict(dict)
        for name, n in self.nodes.items():
            rank_node[n.rank][name] = n
        self.rank_node = rank_node

    def set_node_left_right(self):
        if not self.rank_node:
            self.set_rank_node()

        rank_nodes = {}
        for rank in self.rank_node:
            rank_nodes[rank] = sorted([n for name, n in self.rank_node[rank].items()], key=lambda x: x.order)

        for rank in rank_nodes:
            for i in range(len(rank_nodes[rank]) - 1):
                prev_n, post_n = rank_nodes[rank][i], rank_nodes[rank][i+1]
                prev_n.set_right_n(post_n.name)
                post_n.set_left_n(prev_n.name)

    def minimize_cross(self, max_iteration=20, verbose=True):
        g, right_v_r_i, left_v_r_i = self.init_order()
        best_g = g.copy()
        
        if verbose:
            print('Edge crossings before minimization: {}'.format(best_g.get_crossing()))

        for iter in range(max_iteration):
            g.wmedian(right_v_r_i, left_v_r_i, iter, downward=True)
            temp_g = self.transpose(g, right_v_r_i, downward=True)
            temp_g = self.transpose(temp_g, left_v_r_i, downward=True)

            if temp_g.get_crossing() < best_g.get_crossing():
                best_g = temp_g

        for iter in range(max_iteration):
            g.wmedian(right_v_r_i, left_v_r_i, iter, downward=False)
            temp_g = self.transpose(g, right_v_r_i, downward=False)
            temp_g = self.transpose(temp_g, left_v_r_i, downward=False)

            if temp_g.get_crossing() < best_g.get_crossing():
                best_g = temp_g

        if verbose:
            print('Edge crossings after minimization: {}'.format(best_g.get_crossing()))

        return best_g

    def naive_drawing(self):
        edges = {}
        for key, e in self.edges.items():
            if e.snode.rank < e.enode.rank:
                edges[key] = {
                    'freq': e.freq,
                    'data': [[e.snode.x, e.snode.y], [e.enode.x, e.enode.y]],
                    'backedge': False,
                    'rank_diff': abs(e.enode.rank - e.snode.rank),
                    'bidirection': False,
                    'nodes': [e.snode, e.enode]
                }
            elif e.snode.rank > e.enode.rank:
                if (e.enode.name, e.snode.name) in self.edges.keys():
                    edges[key] = {
                        'freq': e.freq,
                        'data': [[e.snode.x, e.snode.y], [e.enode.x - self.order_width/5, (e.snode.y + e.enode.y)/2], [e.enode.x, e.enode.y]],
                        'backedge': True,
                        'rank_diff': abs(e.enode.rank - e.snode.rank),
                        'bidirection': False,
                        'nodes': [e.snode, e.enode]
                    }
                else:
                    edges[key] = {
                        'freq': e.freq,
                        'data': [[e.snode.x, e.snode.y], [e.enode.x, e.enode.y]],
                        'backedge': True,
                        'rank_diff': abs(e.enode.rank - e.snode.rank),
                        'bidirection': False,
                        'nodes': [e.snode, e.enode]
                    }
            else:
                tick = 0.5 * self.rank_height / max(self.right_max_order, abs(self.left_max_order))
                if abs(e.snode.order - e.enode.order) == 1:
                    edges[key] = {
                        'freq': e.freq,
                        'data': [[e.snode.x, e.snode.y], [e.enode.x, e.enode.y]],
                        'backedge': False,
                        'rank_diff': abs(e.enode.rank - e.snode.rank),
                        'bidirection': True,
                        'nodes': [e.snode, e.enode]
                    }
                else:
                    order_diff = abs(e.snode.order - e.enode.order)
                    if e.snode.order < e.enode.order:
                        edges[key] = {
                            'freq': e.freq,
                            'data': [[e.snode.x, e.snode.y], [(e.snode.x + e.enode.x)/2, e.snode.y - tick * order_diff], [e.enode.x, e.enode.y]],
                            'backedge': False,
                            'rank_diff': abs(e.enode.rank - e.snode.rank),
                            'bidirection': False,
                            'nodes': [e.snode, e.enode]
                        }
                    else:
                        edges[key] = {
                            'freq': e.freq,
                            'data': [[e.snode.x, e.snode.y], [(e.snode.x + e.enode.x)/2, e.snode.y + tick * order_diff], [e.enode.x, e.enode.y]],
                            'backedge': True,
                            'rank_diff': abs(e.enode.rank - e.snode.rank),
                            'bidirection': False,
                            'nodes': [e.snode, e.enode]
                        }
        self.org_edges = edges

    def init_coord(self, consider_order=False):
        xcoord, ycoord = {}, {}

        if consider_order:
            center = self.order_width * (abs(self.left_max_order) + 1)
            for name, n in self.nodes.items():
                n.calculate_node_x_y(center, self.order_width, self.rank_height, self.node_width, self.node_height)
                xcoord[n.name] = n.x 
        else:
            rank_nodes = {}
            for rank in self.rank_node:
                rank_nodes[rank] = sorted([n for name, n in self.rank_node[rank].items()], key=lambda x: x.order)

            for rank in rank_nodes:
                for idx, n in enumerate(rank_nodes[rank]):
                    xcoord[n.name] = (idx + 1) * self.order_width

        for n in self.nodes.values():
            ycoord[n.name] = (n.rank + 1) * self.rank_height
        
        return xcoord, ycoord

    def get_downward_neighbors(self, n):
        return [self.nodes[adj_n] for adj_n in self.adj_nodes[n.name] if self.nodes[adj_n].rank in [n.rank + 1]]

    def get_upward_neighbors(self, n):
        return [self.nodes[adj_n] for adj_n in self.adj_nodes[n.name] if self.nodes[adj_n].rank in [n.rank - 1]]

    def get_node_x_left_median(self, xcoord, n, median_value):
        eps = self.eps

        if n.left_n:
            left_n = self.nodes[n.left_n]
            left_margin = xcoord[left_n.name] + ((left_n.width + n.width) / 2) + eps
        else:
            left_margin = -float('inf')

        if left_margin <= median_value:
            value = median_value
        else:
            value = left_margin
        
        return value

    def get_node_x_median(self, xcoord, n, median_value):
        eps = self.eps

        if n.left_n:
            left_n = self.nodes[n.left_n]
            left_margin = xcoord[left_n.name] + ((left_n.width + n.width) / 2) + eps
        else:
            left_margin = -float('inf')


        if n.right_n:
            right_n = self.nodes[n.right_n]
            right_margin = xcoord[right_n.name] - ((right_n.width + n.width) / 2) - eps
        else:
            right_margin = float('inf')

        if left_margin <= median_value and median_value <= right_margin:
            value = median_value
        elif median_value < left_margin:
            value = left_margin
        elif median_value > right_margin:
            value = right_margin
        else:
            value = left_margin

        return value

    def get_down_up_ward_priority(self):
        # Generate downward and upward priority
        downward_priority = {}
        upward_priority = {}

        for n in self.nodes.values():
            in_edges, out_edges = {}, {}

            for adj_n in self.get_downward_neighbors(n):
                try:
                    in_edges[(n.name, adj_n.name)] = self.edges[(n.name, adj_n.name)].freq
                except KeyError as e:
                    in_edges[(adj_n.name, n.name)] = self.edges[(adj_n.name, n.name)].freq

            for adj_n in self.get_upward_neighbors(n):
                try:
                    out_edges[(adj_n.name, n.name)] = self.edges[(adj_n.name, n.name)].freq
                except KeyError as e:
                    out_edges[(n.name, adj_n.name)] = self.edges[(n.name, adj_n.name)].freq


            downward_priority[n.name] = sum(in_edges.values())
            upward_priority[n.name] = sum(out_edges.values())

        return downward_priority, upward_priority

    def medianpos_v1(self, xcoord):
        backbone_nodes = [n for n in self.nodes.values() if n.is_backbone]
        downward_priority, upward_priority = self.get_down_up_ward_priority()
        downard_sorted_nodes = sorted(self.nodes.values(), key=lambda n: (downward_priority[n.name], n.rank), reverse=True)
        upward_sorted_nodes = sorted(self.nodes.values(), key=lambda n: (upward_priority[n.name], -n.rank), reverse=True)

        for n in downard_sorted_nodes:
            positions = [xcoord[adj_n.name] for adj_n in self.get_downward_neighbors(n)]

            weights = []
            for adj_n in self.get_downward_neighbors(n):
                w = 0
                try:
                    w += self.edges[(n.name, adj_n.name)].freq
                except:
                    pass

                try:
                    w += self.edges[(adj_n.name, n.name)].freq
                except:
                    pass

                weights.append(w)

            if len(positions) > 0:
                # Calculate the median of the occupied positions
                # median_position = np.median(positions)
                median_position = weighted_median(positions, weights)
                xcoord[n.name] = self.get_node_x_median(xcoord, n, median_position)


        for n in upward_sorted_nodes:
            positions = [xcoord[adj_n.name] for adj_n in self.get_upward_neighbors(n)]
            
            weights = []
            for adj_n in self.get_upward_neighbors(n):
                w = 0
                try:
                    w += self.edges[(n.name, adj_n.name)].freq
                except:
                    pass

                try:
                    w += self.edges[(adj_n.name, n.name)].freq
                except:
                    pass

                weights.append(w)

            if len(positions) > 0:
                # Calculate the median of the occupied positions
                # median_position = np.median(positions)
                median_position = weighted_median(positions, weights)          
                xcoord[n.name] = self.get_node_x_median(xcoord, n, median_position)

    def medianpos_v2(self, xcoord):
        backbone_nodes = [n for n in self.nodes.values() if n.is_backbone]
        downward_priority, upward_priority = self.get_down_up_ward_priority()
        downard_sorted_nodes = sorted(self.nodes.values(), key=lambda n: (downward_priority[n.name], n.rank), reverse=True)
        upward_sorted_nodes = sorted(self.nodes.values(), key=lambda n: (upward_priority[n.name], -n.rank), reverse=True)

        if self.backbone:
            for n in self.backbone.nodes.values():
                xcoord[n.name] = max([xcoord[n.name] for n in backbone_nodes])

        for n in downard_sorted_nodes:
            if not n.is_backbone:
                if n.is_backbone:
                    positions = [xcoord[n.name] for n in backbone_nodes]
                else:
                    positions = [xcoord[adj_n.name] for adj_n in self.get_downward_neighbors(n)]

                if len(positions) > 0:
                    # Calculate the median of the occupied positions
                    median_position = np.median(positions)
                    if n.is_backbone:
                        xcoord[n.name] = np.mean(positions)
                    else:
                        xcoord[n.name] = self.get_node_x_median(xcoord, n, median_position)


        for n in upward_sorted_nodes:
            if not n.is_backbone:
                if n.is_backbone:
                    positions = [xcoord[n.name] for n in backbone_nodes]
                else:
                    positions = [xcoord[adj_n.name] for adj_n in self.get_upward_neighbors(n)]

                if len(positions) > 0:
                    # Calculate the median of the occupied positions
                    median_position = np.median(positions)
                    if n.is_backbone:
                        xcoord[n.name] = np.mean(positions)
                    else:
                        xcoord[n.name] = self.get_node_x_median(xcoord, n, median_position)

    def minedge(self, xcoord):
        for e in self.edges.values():
            # Only consider the edges between real nodes
            if e.snode.is_real and e.enode.is_real:
                # Forward edge
                if e.snode.rank < e.enode.rank:
                    positions = [xcoord[n.name] for n in self.get_upward_neighbors(e.snode)]
                    median_position = np.median(positions)
                    xcoord[e.key] = [median_position, median_position]
                elif e.snode.rank > e.enode.rank:
                    positions = [xcoord[n.name] for n in self.get_downward_neighbors(e.snode)]
                    median_position = np.median(positions)
                    xcoord[e.key] = [median_position, median_position]

    def minnode(self, xcoord):
        queue = []

        for n in self.nodes.values():
            queue.append(n)

        for i in range(10 * len(self.nodes)):
            target_n = queue.pop()

            upward_positions = [xcoord[adj_n.name] for adj_n in self.get_upward_neighbors(target_n)]
            downward_positions = [xcoord[adj_n.name] for adj_n in self.get_downward_neighbors(target_n)]

            positions = sorted(upward_positions + downward_positions)
            median_position = np.median(positions)

            xcoord[target_n.name] = self.get_node_x_median(xcoord, target_n, median_position)

            for adj_n in self.adj_nodes[target_n.name]:
                if self.nodes[adj_n] not in queue:
                    queue.append(self.nodes[adj_n])

    def minpath(self, xcoord):
        org_e = self.get_org_e()
        for e in org_e.values():
            is_right = e[1].is_right
            target_ns = e
            if len(target_ns) > 0:
                value = min([xcoord[n.name] for n in target_ns]) if not is_right else max([xcoord[n.name] for n in target_ns])
                for i in range(1, len(e) - 1):
                    n = e[i]
                    xcoord[n.name] = self.get_node_x_median(xcoord, n, value)

    def get_backbone_left_most(self, xcoord, backbone_nodes):
        left_most_x = 0
        for n in backbone_nodes:
            x = self.get_node_x_median(xcoord, n, 0)
            if left_most_x < x:
                left_most_x = x
        return left_most_x

    def packcut_backbones(self, xcoord):
        backbone_nodes = [n for n in self.nodes.values() if n.is_backbone]
        x = self.get_backbone_left_most(xcoord, backbone_nodes)
        
        for n in backbone_nodes:
            xcoord[n.name] = x

    def packcut(self, xcoord):
        eps = self.eps
        
        # Find minimum xcoordinate and move all nodes simultaneously
        # min_n_x = sorted([(name, x) for name, x in xcoord.items()], key=lambda x: x[1])
        # (min_n, min_x) = min_n_x[0]
        # for name, x in xcoord.items():
        #     xcoord[name] = xcoord[name] - min_x + eps + self.nodes[min_n].width


        coord_sorted = sorted([(name, x) for name, x in xcoord.items()], key=lambda x: x[1])
        coord_sorted = [name for (name, x) in coord_sorted]

        # for name in coord_sorted:
        #     n = self.nodes[name]
        #     if not n.is_backbone:
        #         left_most_x = self.get_node_x_median(xcoord, n, 0)
        #         xcoord[n.name] = left_most_x

        # backbone_n_max_width = max([n.width for n in self.backbone.nodes.values()])

        for i in range(len(coord_sorted) - 1):
            n_a_x, n_b_x = xcoord[coord_sorted[i]], xcoord[coord_sorted[i+1]]
            n_a_width, n_b_width = self.nodes[coord_sorted[i]].width, self.nodes[coord_sorted[i+1]].width

            if n_a_x != n_b_x:
                # xdiff = n_b_x - n_a_x - (n_b_width + n_a_width) / 2
                xdiff = n_b_x - n_a_x

                # if xdiff > eps:
                for j in range(i+1, len(coord_sorted)):
                    name = coord_sorted[j]
                    if not self.nodes[name].is_backbone:
                        pos = xcoord[name] - xdiff + eps
                        pos = xcoord[name] - xdiff
                        xcoord[name] = self.get_node_x_median(xcoord, self.nodes[name], pos)

    def xlength(self, xcoord):
        xlength = 0
        for e in self.edges.values():
            param = None
            if e.snode.is_real and e.enode.is_real: param = 1
            elif e.snode.is_real or e.enode.is_real: param = 2
            else: param = 8

            xlength += param * e.freq * abs(xcoord[e.snode.name] - xcoord[e.enode.name])

        return xlength

    def set_node_width(self, real_node_width=12, virtual_node_width=30):
        for n in self.nodes.values():
            if n.is_real:
                name = n.name.replace(' ', '')
                width = real_node_width * len(name)
                n.width = width if width >= self.node_width else self.node_width
            else:
                n.width = virtual_node_width
    
    def position_node_heuristic_v1(self, consider_order=False, max_iteration=10):
        self.set_node_width(real_node_width=20)
        self.set_node_left_right()

        xcoord, ycoord = self.init_coord(consider_order=consider_order)

        xbest = copy.deepcopy(xcoord)

        for i in range(max_iteration):
            self.medianpos_v1(xcoord)
            self.packcut(xcoord)
            self.minpath(xcoord)
    
            if self.xlength(xcoord) < self.xlength(xbest):
                xbest = copy.deepcopy(xcoord)

        xbest = copy.deepcopy(xcoord)

        for name, x in xbest.items():
            if type(name) is not tuple:
                self.nodes[name].x = x
            else:
                self.edges[name].x1 = x[0]
                self.edges[name].x2 = x[1]

        for name, y in ycoord.items():
            self.nodes[name].y = y

        self.xcoord = xcoord
        self.ycoord = ycoord

    def position_node_heuristic_v2(self, consider_order=False, max_iteration=10):
        self.set_node_width(real_node_width=20, virtual_node_width=20)
        self.set_node_left_right()

        xcoord, ycoord = self.init_coord(consider_order=consider_order)

        xbest = copy.deepcopy(xcoord)

        for i in range(max_iteration):
            self.medianpos_v2(xcoord)
            self.packcut(xcoord)
            self.packcut_backbones(xcoord)
            self.packcut(xcoord)
            self.minpath(xcoord)
    
            if self.xlength(xcoord) < self.xlength(xbest):
                xbest = copy.deepcopy(xcoord)

        xbest = copy.deepcopy(xcoord)
        self.medianpos_v2(xbest)
        # self.packcut(xbest)
        # self.packcut_backbones(xbest)
        # self.medianpos(xbest)
        self.minpath(xbest)


        for name, x in xbest.items():
            if type(name) is not tuple:
                self.nodes[name].x = x
            else:
                self.edges[name].x1 = x[0]
                self.edges[name].x2 = x[1]

        for name, y in ycoord.items():
            self.nodes[name].y = y

        self.xcoord = xcoord
        self.ycoord = ycoord

    def spline_drawing(self, max_fit=True):
        edges = sorted(self.edges.values(), key=lambda x: x.snode.rank)
        org_edges = {}
        
        for e in edges:
            org_e = e.org_e
            
            # Forward edge
            if e.snode.rank < e.enode.rank:
                if org_e.key not in org_edges.keys():
                    org_edges[org_e.key] = {
                        'freq': e.freq,
                        'data': [[e.snode.x, e.snode.y]],
                        'backedge': False,
                        'rank_diff': abs(org_e.enode.rank - org_e.snode.rank),
                        'bidirection': False,
                        'nodes': [e.snode]
                    }
                org_edges[org_e.key]['data'].append([e.enode.x, e.enode.y - e.enode.height / 2])
                org_edges[org_e.key]['nodes'].append(e.enode)
            
            # Backward edge
            elif e.snode.rank > e.enode.rank:
                if (e.enode.name, e.snode.name) not in self.edges.keys():
                    if org_e.key not in org_edges.keys():
                        org_edges[org_e.key] = {
                            'freq': e.freq,
                            'data': [[e.enode.x, e.enode.y + e.enode.height / 2]],
                            'backedge': True,
                            'rank_diff': abs(org_e.enode.rank - org_e.snode.rank),
                            'bidirection': False,
                            'nodes': [e.enode]
                        }
                    org_edges[org_e.key]['data'].insert(0, [e.snode.x, e.snode.y])
                    org_edges[org_e.key]['nodes'].insert(0, e.snode)
                else:
                    if org_e.key not in org_edges.keys():
                        org_edges[org_e.key] = {
                            'freq': e.freq,
                            'data': [[e.snode.x, e.snode.y], [e.enode.x - 50, (e.snode.y + e.enode.y)/2], [e.enode.x, e.enode.y]],
                            'backedge': True,
                            'rank_diff': abs(org_e.enode.rank - org_e.snode.rank),
                            'bidirection': False,
                            'nodes': [e.snode, e.enode]
                        }
            
            # Horizontal edge
            else:
                tick = 1 * self.rank_height / max(self.right_max_order, abs(self.left_max_order))
                if org_e.key not in org_edges.keys():
                    (snode, enode) = e.key
                    order_diff = e.snode.order - e.enode.order
                    # if abs(order_diff) == 1:
                        
                    #     # Horizonatal bidirection edge
                    #     bidirection = False

                    #     if (enode, snode) in self.edges.keys():
                    #         bidirection = True

                    #     org_edges[org_e.key] = {
                    #         'freq': e.freq,
                    #         'data': [[e.snode.x, e.snode.y], [e.enode.x, e.enode.y]],
                    #         'backedge': False if order_diff < 0 else True,
                    #         'bidirection': bidirection,
                    #         'rank_diff': abs(org_e.enode.rank - org_e.snode.rank),
                    #         'nodes': [e.snode, e.enode]
                    #     }
                    if order_diff < 0:
                        org_edges[org_e.key] = {
                            'freq': e.freq,
                            'data': [[e.snode.x + e.snode.width / 2, e.snode.y - 3],
                                [(e.snode.x + e.snode.width / 2 + e.enode.x - e.enode.width / 2) / 2, e.enode.y + tick * order_diff],
                                [e.enode.x - e.enode.width / 2, e.enode.y - 3]],
                            'backedge': False,
                            'rank_diff': abs(org_e.enode.rank - org_e.snode.rank),
                            'bidirection': False,
                            'nodes': [e.snode, e.enode]
                        }
                    else:
                        org_edges[org_e.key] = {
                            'freq': e.freq,
                            'data': [[e.snode.x - e.snode.width / 2, e.snode.y + 3],
                                [(e.snode.x - e.snode.width / 2 + e.enode.x + e.enode.width / 2) / 2, e.enode.y + tick * order_diff],
                                [e.enode.x + e.enode.width / 2, e.enode.y + 3]],
                            'backedge': True,
                            'rank_diff': abs(org_e.enode.rank - org_e.snode.rank),
                            'bidirection': False,
                            'nodes': [e.snode, e.enode]
                        }
        if max_fit:
            for e in org_edges:
                if e['rank_diff'] > 1:
                    max_order = max([n.order for n in e['nodes']])
                    max_x = max([coord[0] for coord in e['data']])
                    min_order = min([n.order for n in e['nodes']])
                    min_x = min([coord[0] for coord in e['data']])
                    
                    for i, coord in enumerate(e['data']):
                        if i != 0 and i!= len(e['data']) - 1:
                            e['data'][i][0] = max_x if max_order > 0 else min_x

        self.org_edges = org_edges
        
    def position_node(self):
        self.set_node_width(real_node_width=20)
        # self.set_node_left_right()

        svg_width = max(self.order_width * (self.right_max_order + abs(self.left_max_order) + 2), 2600)
        svg_height = self.rank_height * (self.max_rank + 2)
        self.svg_width, self.svg_height = svg_width, svg_height
        center = self.order_width * (abs(self.left_max_order) + 1)

        for name, n in self.nodes.items():
            n.calculate_node_x_y(center, self.order_width, self.rank_height, self.node_width, self.node_height)
        for name, e in self.edges.items():
            e.calculate_edge_x_y()

    def output_graph(self, filename):

        # self.position_node()

        edges = [{
            'key': key,
            'freq': e['freq'],
            'data': e['data'],
            'backedge': e['backedge'],
            'bidirection': e['bidirection'] if 'bidirection' in e.keys() else None
        } for key, e in self.org_edges.items()]

        max_freq, min_freq = max([e.freq for key, e in self.edges.items()]), min([e.freq for key, e in self.edges.items()])

        if max_freq == min_freq:
            min_freq = 1

        max_x, max_n = 0, None
        for n in self.nodes.values():
            if n.x > max_x:
                max_x = n.x
                max_n = n

        svg_width = max_x + max_n.width + 20
        svg_height = self.rank_height * (self.max_rank + 2)
        
        output = {
            'nodes': self.nodes,
            'edges': edges,
            'max_freq': max_freq,
            'min_freq': min_freq,
            'svg_width': svg_width,
            'svg_height': svg_height,
            'node_width': self.node_width,
            'node_height': self.node_height
        }
        self.output = output

        output_str = json.dumps(output, default=lambda o: o.__dict__, sort_keys=True, indent=4)
        with open(filename, 'w') as f:
            json.dump(output_str, f)

