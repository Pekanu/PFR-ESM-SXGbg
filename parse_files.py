
import numpy as np

def get_class_label(dataset, fold):
    class_label = 0
    if(dataset == "dd" or dataset == "edd"):
        if(fold >= 1 and fold <= 6):
            class_label=1
        elif(fold >=7 and fold <= 15):
            class_label=2
        elif(fold >=16 and fold <= 24):
            class_label=3
        else:
            class_label=4

    elif(dataset == "tg"):
        if(fold >= 1 and fold <= 6):
            class_label=1
        elif(fold >=7 and fold <= 15):
            class_label=2
        elif(fold >=16 and fold <= 25):
            class_label=3
        else:
            class_label=4

    elif(dataset == "25_SCOPe_DDEDDTG"):
        if(fold >= 1 and fold <= 8):
            class_label=1
        elif(fold >=9 and fold <= 21):
            class_label=2
        elif(fold >=22 and fold <= 32):
            class_label=3
        else:
            class_label=4

    else:
        class_label=0
    return class_label




def load_labels(label_file):
    f = open(label_file)
    labels = {}
    for line in f:
        toks = line.split()
        labels[toks[1].upper()] = int(toks[0])
    return labels

def parse_hmm(fname):
    f = open(fname)
    line=f.readline()
    while line[0]!='#':
        line=f.readline()   
    f.readline()
    f.readline()
    f.readline()
    f.readline()    
    seq = []
    extras = np.zeros([0,10])
    prob = np.zeros([0,20])
    line = f.readline()
    while line[0:2]!='//':
        lineinfo = line.split()
        seq.append(lineinfo[0])  
        probs_ = [2**(-float(lineinfo[i])/1000) if lineinfo[i]!='*' else 0. for i in range(2,22)]
        prob = np.concatenate((prob,np.matrix(probs_)),axis=0)
        
        line = f.readline()
        lineinfo = line.split()
        extras_ = [2**(-float(lineinfo[i])/1000) if lineinfo[i]!='*' else 0. for i in range(0,10)]
        extras = np.concatenate((extras,np.matrix(extras_)),axis=0)
        
        line = f.readline()
        assert len(line.strip())==0
        
        line = f.readline()
    return (''.join(seq),prob,extras)
