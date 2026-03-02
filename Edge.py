class Edge():
    def __init__(self, snode, enode, freq=None, org_e=None, x1=None, y1=None, x2=None, y2=None, rank_assigned=False, is_backbone=None):
        self.key = (snode.name, enode.name)
        self.snode, self.enode = snode, enode
        self.freq = freq
        self.org_e = org_e
        self.x1 = x1
        self.y1 = y1
        self.x2 = x2
        self.y2 = y2
        self.rank_assigned = rank_assigned
        self.is_backbone = is_backbone

    def __eq__(self, other):
        return self.snode.name == other.snode.name and self.enode.name == other.enode.name

    def __hash__(self):
        return hash(self.snode.name, self.enode.name)
        
    def set_freq(self, freq):
        self.freq = freq

    def set_org_e(self, org_e):
        self.org_e = org_e

    def set_is_backbone(self, is_backbone):
        self.is_backbone = is_backbone
        
    def calculate_edge_x_y(self):
        self.x1, self.y1 = self.snode.x, self.snode.y
        self.x2, self.y2 = self.enode.x, self.enode.y

    def is_online(self, x, y):
        x1, y1 = self.snode.x, self.snode.y
        x2, y2 = self.enode.x, self.enode.y
        
        if x1 == x and y1 == y:
            return False
        if x2 == x and y2 == y:
            return False
        if min(x1, x2) <= x and x <= max(x1, x2) and min(y1, y2) <= y and y <= max(y1, y2):
            return True
        else: return False
            
    def is_intersect(self, edge, verbose=False):
        e1_x1, e1_y1 = self.snode.x, self.snode.y
        e1_x2, e1_y2 = self.enode.x, self.enode.y
        e2_x1, e2_y1 = edge.snode.x, edge.snode.y
        e2_x2, e2_y2 = edge.enode.x, edge.enode.y
        
        a1 = e1_y2 - e1_y1
        b1 = e1_x1 - e1_x2
        c1 = a1 * e1_x1 + b1 * e1_y1

        a2 = e2_y2 - e2_y1
        b2 = e2_x1 - e2_x2
        c2 = a2 * e2_x1 + b2 * e2_y1

        det = a1*b2 - a2*b1

        if det == 0:
            return False
        else:
            x = round((b2*c1 - b1*c2)/det, 5)
            y = round((a1*c2 - a2*c1)/det, 5)
            if verbose == True:
                print('e1 ({}, {})->({}, {})'.format(e1_x1, e1_y1, e1_x2, e1_y2))
                print('e2 ({}, {})->({}, {})'.format(e2_x1, e2_y1, e2_x2, e2_y2))
                print('Intersect ({}, {})'.format(x, y))
            if self.is_online(x, y) and edge.is_online(x, y):
                return True
            else:
                return False