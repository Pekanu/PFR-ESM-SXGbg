import numpy as np
  
def bigram_features0(matrx):
    return np.array((matrx[:-1,:].T*matrx[1:,:]).flatten().reshape(400))

def bigram_features1(matrx):
    return np.array((matrx[:-2,:].T*matrx[2:,:]).flatten().reshape(400))

def bigram_features2(matrx):
    return np.array((matrx[:-3,:].T*matrx[3:,:]).flatten().reshape(400))

def bigram_features3(matrx):
    return np.array((matrx[:-4,:].T*matrx[4:,:]).flatten().reshape(400))

def bigram_features4(matrx):
    return np.array((matrx[:-5,:].T*matrx[5:,:]).flatten().reshape(400))

def bigram_features5(matrx):
    return np.array((matrx[:-6,:].T*matrx[6:,:]).flatten().reshape(400))

def bigram_features6(matrx):
    return np.array((matrx[:-7,:].T*matrx[7:,:]).flatten().reshape(400))
    

