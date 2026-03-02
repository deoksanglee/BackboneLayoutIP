class Node():
    def __init__(self, name, is_real=None, is_backbone=None, rank=None, order=None, x=None, y=None, cross_order=None, is_start=None, is_end=None):
        self.name = name
        self.is_real = is_real
        self.rank = rank
        self.order = order
        self.is_right = True
        self.is_backbone = is_backbone
        self.x = x
        self.y = y

        self.left_n = None
        self.right_n = None
        self.width = 0
        self.height = 40

        self.cross_order = cross_order

        self.freq = 0

        self.is_start = is_start
        self.is_end = is_end

    def __eq__(self, other):
        return self.name == other.name

    def __hash__(self):
        return hash(self.name)
        
    def set_rank(self, rank):
        self.rank = rank

    def set_order(self, order):
        self.order = order

    def set_rank_order(self, rank, order):
        self.rank, self.order = rank, order

    def set_is_real(self, is_real):
        self.is_real = is_real

    def set_is_backbone(self, is_backbone):
        self.is_backbone = is_backbone

    def set_x(self, x):
        self.x = x

    def set_y(self, y):
        self.y = y

    def set_cross_order(self, cross_order):
        self.cross_order = cross_order

    def set_is_right(self, is_right):
        self.is_right = is_right

    def calculate_node_x_y(self, center, order_width, rank_height, node_width, node_height):
        self.x = round(center + order_width * self.order, 5)
        self.y = rank_height * (self.rank + 1)

    def set_left_n(self, n):
        self.left_n = n

    def set_right_n(self, n):
        self.right_n = n

    def increment_freq(self, freq):
        self.freq += freq

    def set_start_node(self):
        self.is_start = True

    def set_end_node(self):
        self.is_end = True
