class Component():
    def __init__(self, nodes):
        self.nodes = nodes
        self.direction = 'Right'

    def size(self, is_real=False):
        return len(self.nodes) if is_real == False else len([n for n in self.nodes if n.is_real])
        
    def move_to_left(self):
        self.direction = 'Left'
        for n in self.nodes:
            n.set_is_right(False)

    def move_to_right(self):
        self.direction = 'Right'
        for n in self.nodes:
            n.set_is_right(True)

    def is_right(self):
        return self.direction == 'Right'

    def is_left(self):
        return self.direction == 'Left'

    def include_node(self, name):
        return True if len([n for n in self.nodes if n.name == name]) > 0 else False

    def __len__(self):
        return len(self.nodes)
