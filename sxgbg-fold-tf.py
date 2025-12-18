import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Suppress TensorRT and other warnings
os.environ['CUDA_VISIBLE_DEVICES'] = ''   # Disable GPU

import glob
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras import layers
from tensorflow.keras.layers import Layer, Dense, Dropout, LSTM, GRU, Conv1D, Conv2D, Conv2DTranspose, MaxPooling2D, AveragePooling2D, UpSampling2D
from tensorflow.keras.layers import concatenate, GlobalMaxPooling1D, Flatten, BatchNormalization
from tensorflow.keras.layers import Activation, Reshape, TimeDistributed, Embedding, Input
from tensorflow.keras.optimizers import Adam, SGD, RMSprop, Adamax, Adadelta, Adagrad, Nadam
from tensorflow.keras.callbacks import TensorBoard, EarlyStopping, ModelCheckpoint
from tensorflow.keras.regularizers import l2
from sklearn.model_selection import KFold, StratifiedKFold
from tqdm import tqdm

import parse_files as p
from features import bigram_features0, bigram_features1, bigram_features2, bigram_features3, bigram_features4, bigram_features5

from numpy.random import seed

# Optimize CPU performance
tf.config.threading.set_inter_op_parallelism_threads(8)  # Parallel operations
tf.config.threading.set_intra_op_parallelism_threads(8)  # Parallel computations

# clsfeature = True
clsfeature = False

rawdata = 'hmm'
# rawdata = 'pssm'

# predtype = 'Class'
predtype = 'Fold'

# dataset = 'dd'
# dataset = 'edd'
# dataset = 'tg'
dataset = 'scope'
#dataset = '25_SCOPe_DDEDDTG'

np.random.seed(0)
tf.random.set_seed(0)

labels = []
hmm = []
pssm = []
seq = []
seqlen = 200
biGram_features0 = []
biGram_features1 = []
biGram_features2 = []
biGram_features3 = []
biGram_features4 = []
biGram_features5 = []

# Load all the filenames of PSSM's
filelist = glob.glob('../data/'+dataset+'/'+rawdata+'/*.txt')

# Read all the labels of the given dataset
if dataset == "scope":
    label_for_seq = pd.read_csv("./astral_2_08_final.csv") # Make sure all the sequences are in uppercase
else:
    label_for_seq = p.load_labels('../data/'+dataset+'_'+predtype+'_labels.txt')

# Read all the HMM and PSSM matrices of the given dataset
for i in range(0, len(filelist)):
    # HMM data
    if(rawdata == 'hmm'):
        seq_hmm,prob_hmm,extras_hmm = p.parse_hmm(filelist[i])
        tempseq = seq_hmm.upper()
        seq.append(tempseq)
        if dataset == "scope":
            labels.append(label_for_seq.loc[label_for_seq["sequence"] == tempseq]["fold"].values[0])
        else:
            labels.append(label_for_seq[seq_hmm.upper()])
        if(clsfeature):
            biGram_features0.append(((np.append((bigram_features0(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features1.append(((np.append((bigram_features1(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features2.append(((np.append((bigram_features2(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features3.append(((np.append((bigram_features3(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features4.append(((np.append((bigram_features4(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features5.append(((np.append((bigram_features5(prob_hmm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        else:
            biGram_features0.append(bigram_features0(prob_hmm))
            biGram_features2.append(bigram_features2(prob_hmm))
            biGram_features3.append(bigram_features3(prob_hmm))
            biGram_features4.append(bigram_features4(prob_hmm))
            biGram_features1.append(bigram_features1(prob_hmm))
            biGram_features5.append(bigram_features5(prob_hmm))

        norm_hmm = prob_hmm + 0.01
        if(len(norm_hmm) < seqlen):
            for j in range(seqlen-len(norm_hmm)):
                norm_hmm = np.concatenate((norm_hmm,norm_hmm[0]*0))
        else:
            norm_hmm = norm_hmm[:seqlen]
        hmm.append(norm_hmm)

    # PSSM data
    else:  
        seq_pssm,prob_pssm,lprob_pssm,extra_pssm = p.parse_pssm(filelist[i])
        tempseq = seq_pssm.upper()
        seq.append(tempseq)
        labels.append(label_for_seq[seq_pssm.upper()])    
        if(clsfeature):
            biGram_features0.append(((np.append((bigram_features0(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features1.append(((np.append((bigram_features1(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features2.append(((np.append((bigram_features2(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features3.append(((np.append((bigram_features3(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features4.append(((np.append((bigram_features4(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
            biGram_features5.append(((np.append((bigram_features5(prob_pssm)), (p.get_class_label(dataset, label_for_seq[tempseq])))).reshape(1, -1)))
        else:
            biGram_features0.append(bigram_features0(prob_pssm))
            biGram_features2.append(bigram_features2(prob_pssm))
            biGram_features3.append(bigram_features3(pssm))
            biGram_features4.append(bigram_features4(prob_pssm))
            biGram_features1.append(bigram_features1(prob_pssm))
            biGram_features5.append(bigram_features5(prob_pssm))

        norm_pssm = prob_pssm + 0.01
        if(len(norm_pssm) < seqlen):
            for j in range(seqlen-len(norm_pssm)):
                norm_pssm = np.concatenate((norm_pssm,norm_pssm[0]*0))
        else:
            norm_pssm = norm_pssm[:seqlen]
        pssm.append(norm_pssm)

labels = np.array(labels)
num_classes = len(np.unique(labels))
foldlabels = pd.get_dummies(labels).values
sequences = np.array(seq)
biGram0 = np.array(biGram_features0)
biGram1 = np.array(biGram_features1)
biGram2 = np.array(biGram_features2)
biGram3 = np.array(biGram_features3)
biGram4 = np.array(biGram_features4)
biGram5 = np.array(biGram_features5)
hmm = np.array(hmm)
pssm = np.array(pssm)

if(rawdata == 'hmm'):
    matrixdata = hmm
else:
    matrixdata = pssm

# Log data shapes for debugging
print(f"matrixdata shape: {matrixdata.shape}")
print(f"foldlabels shape: {foldlabels.shape}")
print(f"biGram0 shape: {biGram0.shape}")
print(f"sequences shape: {sequences.shape}")

no_filters1 = 4

f = 0
print("Running on CPU with parallel processing")

acc_k_fold = []
kf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)

for train, test in kf.split(sequences, labels):
    f += 1
    X_train, X_test = matrixdata[train], matrixdata[test]
    Y_train, Y_test = foldlabels[train], foldlabels[test]
    X_biGram0_Train, X_biGram0_Test = biGram0[train], biGram0[test]
    X_biGram1_Train, X_biGram1_Test = biGram1[train], biGram1[test]
    X_biGram2_Train, X_biGram2_Test = biGram2[train], biGram2[test]
    X_biGram3_Train, X_biGram3_Test = biGram3[train], biGram3[test]
    X_biGram4_Train, X_biGram4_Test = biGram4[train], biGram4[test]
    X_biGram5_Train, X_biGram5_Test = biGram5[train], biGram5[test]

    # Log train/test shapes
    print(f"Fold {f}:")
    print(f"  X_train shape: {X_train.shape}")
    print(f"  Y_train shape: {Y_train.shape}")
    print(f"  X_biGram0_Train shape: {X_biGram0_Train.shape}")

    # Create tf.data.Dataset for parallel processing
    train_data = {
        'cnn_input': X_train,
        'bigram_input0': X_biGram0_Train,
        'bigram_input1': X_biGram1_Train,
        'bigram_input2': X_biGram2_Train,
        'bigram_input3': X_biGram3_Train,
        'bigram_input4': X_biGram4_Train,
        'bigram_input5': X_biGram5_Train
    }
    test_data = {
        'cnn_input': X_test,
        'bigram_input0': X_biGram0_Test,
        'bigram_input1': X_biGram1_Test,
        'bigram_input2': X_biGram2_Test,
        'bigram_input3': X_biGram3_Test,
        'bigram_input4': X_biGram4_Test,
        'bigram_input5': X_biGram5_Test
    }

    train_dataset = tf.data.Dataset.from_tensor_slices((train_data, Y_train))
    test_dataset = tf.data.Dataset.from_tensor_slices((test_data, Y_test))

    # Optimize dataset with parallel processing
    train_dataset = train_dataset.cache().shuffle(1000).batch(32).prefetch(tf.data.AUTOTUNE)
    test_dataset = test_dataset.cache().batch(32).prefetch(tf.data.AUTOTUNE)

    cnn_input = Input(shape=(seqlen, 20), name='cnn_input')        
    c_input = Reshape((seqlen, 20, 1))(cnn_input)        
    c_output1 = Conv2D(no_filters1, (5, 5), activation='tanh', strides=5, padding='same')(c_input)
    m_output1 = MaxPooling2D((3, 3), strides=3, padding='same')(c_output1)
    f_input = Flatten()(m_output1)
    bigram_input0 = Input(shape=(X_biGram0_Train.shape[1], X_biGram0_Train.shape[2]), name='bigram_input0')
    bg0_input = Flatten()(bigram_input0)
    bigram_input1 = Input(shape=(X_biGram1_Train.shape[1], X_biGram1_Train.shape[2]), name='bigram_input1')
    bg1_input = Flatten()(bigram_input1)
    bigram_input2 = Input(shape=(X_biGram2_Train.shape[1], X_biGram2_Train.shape[2]), name='bigram_input2')
    bg2_input = Flatten()(bigram_input2)
    bigram_input3 = Input(shape=(X_biGram3_Train.shape[1], X_biGram3_Train.shape[2]), name='bigram_input3')
    bg3_input = Flatten()(bigram_input3)
    bigram_input4 = Input(shape=(X_biGram4_Train.shape[1], X_biGram4_Train.shape[2]), name='bigram_input4')
    bg4_input = Flatten()(bigram_input4)
    bigram_input5 = Input(shape=(X_biGram5_Train.shape[1], X_biGram5_Train.shape[2]), name='bigram_input5')
    bg5_input = Flatten()(bigram_input5)

    hybrid_features = concatenate([f_input, bg0_input, bg1_input, bg2_input, bg3_input, bg4_input, bg5_input], axis=-1)
    d_output2 = Dense(512, activation='tanh')(hybrid_features)
    d_output2 = Dense(128, activation='tanh')(d_output2)
    main_output = Dense(foldlabels.shape[1], activation='softmax', name='main_output', kernel_regularizer=l2(0.01))(d_output2)

    model = Model(inputs=[cnn_input, bigram_input0, bigram_input1, bigram_input2, bigram_input3, bigram_input4, bigram_input5], outputs=[main_output])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='categorical_crossentropy', metrics=['accuracy'])

    earlyStopping = EarlyStopping(monitor='val_accuracy', patience=50, verbose=0, mode='auto')
    load_file = "./model/"+dataset+"_SXG_BiGram_best.keras"
    checkpointer = ModelCheckpoint(monitor='val_accuracy', filepath=load_file, verbose=0, save_best_only=True, save_format='keras')

    try:
        history = model.fit(
            train_dataset,
            validation_data=test_dataset,
            epochs=500,
            callbacks=[checkpointer, earlyStopping],
            verbose=0
        )
    except Exception as e:
        print(f"Training failed for fold {f}: {e}")
        continue

    model = tf.keras.models.load_model(load_file)
    score = model.evaluate(
        test_dataset,
        verbose=0
    )
    print("Fold-", f, ": ", score)

    acc_k_fold.append(score[1])

    pred_scores = model.predict(
        test_dataset
    )
    print("pred_scores shape =", pred_scores.shape)

resdata = "Class Features = "+str(clsfeature)+" -- 10-cross fold accuracy of Protein "+predtype+" Prediction of "+dataset+" using "+rawdata+" is :"+str(np.mean(acc_k_fold))+"\n"
print(resdata)
print("10 Fold Accuracies:", acc_k_fold)

print("# of Labels:", num_classes)
print("# of Labels:", foldlabels.shape[1])
print("hybrid_features count:", model.get_layer('concatenate').output_shape)