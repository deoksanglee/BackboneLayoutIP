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
    seq.insert(0, 'Start')
    seq.append('End')
    return seq

