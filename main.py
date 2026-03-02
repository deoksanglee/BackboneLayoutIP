import pandas as pd
import numpy as np
import json
import copy
from collections import defaultdict
import argparse

from Node import Node
from Edge import Edge
from Component import Component
from Graph import Graph
from Evaluator import Evaluator


def preprocess_seq(seq, process_type='type1'):
    seq_processed = []
    if process_type == 'type0':
        seq_processed = seq
    
    elif process_type == 'type1':
        for i in range(len(seq)):
            if i == 0:
                target = seq[i]
                seq_processed.append(seq[i])
            elif seq[i] != target:
                seq_processed.append(seq[i])
                target = seq[i]        
    elif process_type == 'type2':
        for i, item in enumerate(seq):
            if item not in seq_processed:
                seq_processed.append(item)
    
    return seq_processed


def add_se_node(seq):
    seq = copy.deepcopy(seq)
    seq.insert(0, 'Start')
    seq.append('End')
    return seq


def make_graph(seq_df, backbone_idx=0):
    seq_df = seq_df.sort_values(by='freq', ascending=False)
    backbone = []
    nodes = {}
    edges = {}
    v_r_i=defaultdict(list)
    backbone_seq = None
    # backbone_seq = add_se_node(seq_df.loc[0]['seq'])

    nodes['Start'] = Node(name='Start', is_real=True, is_start=True, is_end=False)
    nodes['End'] = Node(name='End', is_real=True, is_start=False, is_end=True)
    for n_name in list(set([n_name for seq in seq_df['seq_processed'].tolist() for n_name in seq])):
        nodes[n_name] = Node(name=n_name, is_real=True)

    for i, item in seq_df.iterrows():
        seq, freq = add_se_node(item['seq_processed']), item['freq']
        seq = preprocess_seq(seq, process_type='type1')
        if i == backbone_idx:
            backbone_seq = seq
        for j, n in enumerate(seq[:-1]):
            snode_name, enode_name = seq[j], seq[j + 1]
            snode, enode = nodes[snode_name], nodes[enode_name]
            nodes[snode.name], nodes[enode.name] = snode, enode
            try: edges[(snode.name, enode.name)].freq += freq
            except KeyError as e:
                e = Edge(snode, enode, freq)
                e.set_org_e(e)
                edges[(snode.name, enode.name)] = e

    return Graph(nodes, edges, v_r_i=v_r_i), backbone_seq


def str2bool(v):
    if isinstance(v, bool):
        return v
    if v.lower() in ('yes', 'true', 't', '1'):
        return True
    elif v.lower() in ('no', 'false', 'f', '0'):
        return False
    else:
        raise argparse.ArgumentTypeError('Boolean value expected.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    
    parser.add_argument('--input_file', type=str)
    parser.add_argument('--filter_ratio', type=float)
    parser.add_argument('--our_method', type=str2bool)
    parser.add_argument('--evaluate', type=str2bool)
    
    args = parser.parse_args()

    with open(args.input_file, 'rb') as f:
        d = json.load(f)['case_variants']
        
    seq_df = pd.DataFrame({'seq': [e['sequence'] for e in d], 'freq': [e['frequency'] for e in d]})
    seq_df = seq_df.sort_values(by='freq', ascending=False).reset_index()
    seq_df['seq_processed'] = seq_df.apply(lambda x: preprocess_seq(x['seq']), axis=1)

    DATA_RANGE = int(len(seq_df) * ((100 - args.filter_ratio) / 100))

    print(args.our_method)
    print('================')
    if args.our_method == True:
        print('Our method is executed!')
        g_our, backbone_seq = make_graph(seq_df[:DATA_RANGE])
        layout = g_our.generate_layout(backbone_seq=backbone_seq, only_real_nodes=False, minimize_cross=True, partition=False, balance='v3')
    else:
        print('Benchmark method is executed!')
        sequences = []
        for idx, info in seq_df[:DATA_RANGE].iterrows():
            sequences.append({
                'sequence': add_se_node(info['seq_processed']),
                'freq': info['freq']
            })
            
        g_prev, backbone_seq = make_graph(seq_df[:DATA_RANGE])
        layout = g_prev.generate_layout(backbone_seq=backbone_seq, only_real_nodes=True, sequence=sequences, our_algorithm=False,
                                               minimize_cross=True, partition=False, balance='v1')


    layout.output_graph('layout.json')

    if args.evaluate:
        ev = Evaluator(layout)
        ev.evaluate(f'evaluation_result_{args.input_file.split('/')[-1].replace('.json', '')}_{args.filter_ratio}_our_{args.our_method}.json')