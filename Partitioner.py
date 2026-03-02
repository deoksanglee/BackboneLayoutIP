from collections import defaultdict
from random import randint
import copy
from Edge import Edge

class Partitioner:
	def __init__(self, g):
		self.g = copy.deepcopy(g)

		virtual_edges = {}
		for (snode, enode), e in self.g.edges.items():
			try:
				self.g.edges[(enode, snode)]
			except:
				virtual_edges[(enode, snode)] = Edge(snode=self.g.nodes[enode],
					enode=self.g.nodes[snode],
					freq=1)

		self.g.edges.update(virtual_edges)

		self.g.init_adj_nodes(directed=False)
		self.partition_num = 0
		self.node_outgoing_degree = {}
		self.node_label = {}

	def partition_graph(self, partition_num=3, eps=1):
		self.partition_num = partition_num
		self.node_outgoing_degree = self.get_node_outgoing_degree()
		gamma = max([deg for name, deg in self.node_outgoing_degree.items()]) - 1
		self.hub_nodes = self.get_hub_nodes(gamma, self.node_outgoing_degree)
		self.inti_label(self.hub_nodes)

		prev_f_lp = 0
		curr_f_lp = 100
		delta = curr_f_lp - prev_f_lp

		while delta > eps:
			print('a')
			node_freq_labels = {}
			# Get the frequent labels
			for name, n in self.g.nodes.items():
				# node_freq_labels[name] = self.get_freq_label(name)
				self.node_label[name] = self.get_freq_label(name)
			# # Update
			# for name, label in node_freq_labels.items():
			# 	self.node_label[name] = label
			# Check unassigned nodes
			self.init_unassigned_nodes()

			prev_f_lp = curr_f_lp
			curr_f_lp = sum([self.F_lp(name, self.node_label[name]) for name in self.g.nodes])
			delta = abs(curr_f_lp - prev_f_lp)

		return self.node_label

	def get_node_outgoing_degree(self):
		node_outgoing_degree = defaultdict(int)

		for key, e in self.g.edges.items():
			(snode, enode) = key
			node_outgoing_degree[snode] += 1

		return node_outgoing_degree

	def get_hub_nodes(self, gamma, node_outgoing_degree):
		return [self.g.nodes[node_name] for node_name, degree in node_outgoing_degree.items() if degree >= gamma]

	def inti_label(self, hub_nodes):
		for name in self.g.nodes:
			self.node_label[name] = None
		
		for i, n in enumerate(hub_nodes):
			# self.node_label[n.name] = self.get_random_label()
			self.node_label[n.name] = i % self.partition_num

	def get_freq_label(self, v):
		label = 0
		label_val = 0
		label_set = self.get_label_set()
		for l in label_set:
			val = self.F_vb(v, l)
			if val > label_val:
				label = l
				label_val = val

		return label

	def init_unassigned_nodes(self):
		unassigned_nodes = set(list(self.g.nodes.keys())) - set(list(self.node_label.keys()))
		for name in unassigned_nodes:
			node_label[name] = self.get_random_label()

	def get_label_set(self):
		return [i+1 for i in range(self.partition_num)]

	def get_random_label(self):
		return randint(1, self.partition_num)

	def P_vb(self, l):
		size_v_l = len([name for name, label in self.node_label.items() if label == l])
		
		return (1 / self.partition_num) - (size_v_l / len(self.g.nodes))

	def P_ec(self, v, l):
		cut_v_l = len([(snode, enode) for (snode, enode) in self.g.edges if snode == v and enode == l])
		return cut_v_l / self.node_outgoing_degree[v]

	def F_lp(self, v, l):
		val = 0
		for adj_n in self.g.adj_nodes[v]:
			if (v, adj_n) in self.g.edges.keys():
				val += self.g.edges[(v, adj_n)].freq * (1 if self.node_label[adj_n] == l else 0)
		return val

	def F_vb(self, v, l, k=0.5):
		lamb = 1
		n = 1 / sum([self.g.edges[(v, adj_n)].freq for adj_n in self.g.adj_nodes[v] if (v, adj_n) in self.g.edges.keys()])

		return n * self.F_lp(v, l) + lamb * (k * self.P_ec(v, l) + (1 - k) * self.P_vb(l))





