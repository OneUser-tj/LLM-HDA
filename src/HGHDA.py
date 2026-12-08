#coding:utf8
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
from base.herbRecommender import herbRecommender
from util.config import OptionConf, dataDir
from scipy.sparse import coo_matrix,hstack
#import tensorflow as tf
import numpy as np
from math import sqrt
from time import strftime,localtime,time
import os
import random
os.environ["CUDA_VISIBLE_0EVICES"]="2"


class HGHDA(herbRecommender):
    def __init__(self,conf,trainingSet=None,testSet=None,fold='[1]'):
        super(HGHDA, self).__init__(conf,trainingSet,testSet,fold)

    def readConfiguration(self):
        super(HGHDA, self).readConfiguration()
        self.use_attr = False
        self.attr_file = 'herb_attribute_multihot.txt'
        if self.config.contains('herb.attribute.setup'):
            opt = OptionConf(self.config['herb.attribute.setup'])
            self.use_attr = opt.isMainOn()
            if opt.contains('-file'):
                self.attr_file = opt['-file']
        if self.use_attr:
            path = os.path.join(dataDir(self.config), self.attr_file)
            self.attr_matrix = np.loadtxt(path, dtype=np.float32)
            assert self.attr_matrix.shape[0] == self.num_herbs, \
                'herb attribute rows %d != num_herbs %d' % (self.attr_matrix.shape[0], self.num_herbs)
            print('Loaded herb attributes %s from %s' % (self.attr_matrix.shape, path))
        self.use_sim = False
        self.sim_file = 'herb_sim_knn10.txt'
        if self.config.contains('herb.sim.setup'):
            opt = OptionConf(self.config['herb.sim.setup'])
            self.use_sim = opt.isMainOn()
            if opt.contains('-file'):
                self.sim_file = opt['-file']
        if self.use_sim:
            path = os.path.join(dataDir(self.config), self.sim_file)
            self.sim_matrix = np.loadtxt(path, dtype=np.float32)
            assert self.sim_matrix.shape == (self.num_herbs, self.num_herbs), \
                'herb sim shape %s != (%d, %d)' % (self.sim_matrix.shape, self.num_herbs, self.num_herbs)
            print('Loaded herb similarity %s from %s' % (self.sim_matrix.shape, path))
        self.use_attrch = False
        self.attrch_file = 'herb_attr_incidence.txt'
        if self.config.contains('herb.attrchannel.setup'):
            opt = OptionConf(self.config['herb.attrchannel.setup'])
            self.use_attrch = opt.isMainOn()
            if opt.contains('-file'):
                self.attrch_file = opt['-file']
        if self.use_attrch:
            path = os.path.join(dataDir(self.config), self.attrch_file)
            self.attr_incidence = np.loadtxt(path, dtype=np.float32)
            assert self.attr_incidence.shape[0] == self.num_herbs, \
                'attr incidence rows %d != num_herbs %d' % (self.attr_incidence.shape[0], self.num_herbs)
            print('Loaded attribute incidence %s from %s' % (self.attr_incidence.shape, path))
        self.use_disch = False
        self.disch_file = 'disease_attr_incidence.txt'
        if self.config.contains('disease.attrchannel.setup'):
            opt = OptionConf(self.config['disease.attrchannel.setup'])
            self.use_disch = opt.isMainOn()
            if opt.contains('-file'):
                self.disch_file = opt['-file']
        if self.use_disch:
            path = os.path.join(dataDir(self.config), self.disch_file)
            self.dis_incidence = np.loadtxt(path, dtype=np.float32)
            assert self.dis_incidence.shape[0] == self.num_diseases, \
                'disease incidence rows %d != num_diseases %d' % (self.dis_incidence.shape[0], self.num_diseases)
            print('Loaded disease incidence %s from %s' % (self.dis_incidence.shape, path))
        self.use_gate = False
        if self.config.contains('gate.fusion.setup'):
            self.use_gate = OptionConf(self.config['gate.fusion.setup']).isMainOn()
        if self.use_gate and not (self.use_attrch or self.use_disch):
            print('gate.fusion.setup requires attrchannel on at least one side; disabled')
            self.use_gate = False
        self.use_typegate = False
        if self.config.contains('type.gate.setup'):
            self.use_typegate = OptionConf(self.config['type.gate.setup']).isMainOn()
        if self.use_typegate and not (self.use_attrch or self.use_disch):
            print('type.gate.setup requires attrchannel on at least one side; disabled')
            self.use_typegate = False
        self.use_layeratt = False
        if self.config.contains('layer.att.setup'):
            self.use_layeratt = OptionConf(self.config['layer.att.setup']).isMainOn()
        self.decoder_mode = 'dot'
        self.decoder_bias = False
        if self.config.contains('decoder.setup'):
            dopt = OptionConf(self.config['decoder.setup'])
            if dopt.contains('-mode'):
                self.decoder_mode = dopt['-mode']
            self.decoder_bias = dopt.contains('-bias')
        self.use_cross = False
        self.cross_bi = False
        if self.config.contains('cross.att.setup'):
            copt = OptionConf(self.config['cross.att.setup'])
            self.use_cross = copt.isMainOn()
            self.cross_bi = copt.contains('-bi')
        if self.use_cross and not (self.use_attrch and self.use_disch):
            print('cross.att.setup requires both attr channels; disabled')
            self.use_cross = False
        if self.use_typegate:
            def _col_types(vocab_name, prefix_order):
                ids = []
                vp = os.path.join(dataDir(self.config), vocab_name)
                with open(vp, encoding='utf-8') as f:
                    for line in f:
                        parts = line.rstrip('\n').split('\t')
                        if len(parts) >= 2:
                            ids.append(prefix_order.index(parts[1].split(':')[0]))
                return ids
            if self.use_attrch:
                self.herb_col_types = _col_types('herb_attr_incidence_vocab.txt', ['P', 'M', 'U', 'T'])
            if self.use_disch:
                self.dis_col_types = _col_types('disease_attr_incidence_vocab.txt', ['B', 'J', 'Z'])
        self.use_shared = False
        self.shared_hfile = 'herb_shared_incidence.txt'
        self.shared_dfile = 'disease_shared_incidence.txt'
        if self.config.contains('shared.channel.setup'):
            opt = OptionConf(self.config['shared.channel.setup'])
            self.use_shared = opt.isMainOn()
            if opt.contains('-herbfile'):
                self.shared_hfile = opt['-herbfile']
            if opt.contains('-disfile'):
                self.shared_dfile = opt['-disfile']
        if self.use_shared:
            self.shared_h = np.loadtxt(os.path.join(dataDir(self.config), self.shared_hfile), dtype=np.float32)
            self.shared_d = np.loadtxt(os.path.join(dataDir(self.config), self.shared_dfile), dtype=np.float32)
            assert self.shared_h.shape[0] == self.num_herbs, 'shared herb rows %d != %d' % (self.shared_h.shape[0], self.num_herbs)
            assert self.shared_d.shape[0] == self.num_diseases, 'shared disease rows %d != %d' % (self.shared_d.shape[0], self.num_diseases)
            assert self.shared_h.shape[1] == self.shared_d.shape[1], 'shared vocab mismatch'
            print('Loaded shared space herb %s disease %s' % (self.shared_h.shape, self.shared_d.shape))

    def buildAdjacencyMatrix(self):
        row, col, entries = [], [], []
        i=0
        for pair in self.data.trainingData:
            # symmetric matrix
            if int(pair[2])!=0:
                row += [self.data.herb[pair[0]]]
                col += [self.data.disease[pair[1]]]
                entries += [1]
                i+=1
        print('i======i',i)
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_herbs,self.num_diseases),dtype=np.float32)
        return u_i_adj

    def buildhcAdjacencyMatrix(self):
        row, col, entries = [], [], []
        for pair in self.data.hcassociation:
            # symmetric matrix
            #x=random.randint(0,1008)
            #y=random.randint(0,1192)
            #row += [x]
            #col += [y]
            row += [self.data.herb[pair[0]]]
            col += [self.data.compound[pair[1]]]
            entries += [1]
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_herbs,self.num_compounds),dtype=np.float32)
        return u_i_adj

    def buildcpAdjacencyMatrix(self):
        row, col, entries = [], [], []
        for pair in self.data.cpassociation:
            # symmetric matrix
            row += [self.data.compound[pair[0]]]
            col += [self.data.protein[pair[1]]]
            entries += [1]
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_compounds,self.num_proteins),dtype=np.float32)
        return u_i_adj
    def buildpdAdjacencyMatrix(self):
        row, col, entries = [], [], []
        for pair in self.data.pdassociation:
            # symmetric matrix
            #x=random.randint(0,7257)
            #y=random.randint(0,11070)
            #row += [x]
            #col += [y]
            row += [self.data.protein[pair[0]]]
            col += [self.data.disease[pair[1]]]
            entries += [1]
        u_i_adj = coo_matrix((entries, (row, col)), shape=(self.num_proteins,self.num_diseases),dtype=np.float32)
        return u_i_adj
    def buildJointAdjacency(self):
        indices = [[self.data.herb[item[0]], self.data.item[item[1]]] for item in self.data.trainingData]
        values = [float(item[2]) / sqrt(len(self.data.trainSet_u[item[0]])) / sqrt(len(self.data.trainSet_i[item[1]]))
                  for item in self.data.trainingData]
        norm_adj = tf.SparseTensor(indices=indices, values=values,
                                   dense_shape=[self.num_herbs, self.num_diseases])
        return norm_adj

    def initModel(self):
        super(HGHDA, self).initModel()
        seed = int(self.evalSettings['-seed']) if self.evalSettings.contains('-seed') else 42
        random.seed(seed)
        np.random.seed(seed)
        tf.set_random_seed(seed)
        #Build adjacency matrix
        A = self.buildAdjacencyMatrix()
        #A=A.dot(A.transpose().dot(A))
        cp=self.buildcpAdjacencyMatrix()
        pd=self.buildpdAdjacencyMatrix()
        hc=self.buildhcAdjacencyMatrix()
        #print('hc-------------type-------------------')
        
        #print(type(hc))
        #print('len hlist',len(self.data.Hlist))
        #print('len clist',len(self.data.Clist))
        #print('len plist',len(self.data.Plist))
        #print('len dlist',len(self.data.Dlist))
   
        #hp=hc.dot(cp)
        #cd=cp.dot(pd)


#####仅使用关联的
        H_c = hc.transpose()
        D_hc_v = H_c.sum(axis=1).reshape(1, -1)
        D_hc_e = H_c.sum(axis=0).reshape(1, -1)
        temp1 = (H_c.multiply(1.0 / D_hc_e)).transpose()
        temp2 = (H_c.transpose().multiply(1.0 / D_hc_v)).transpose()
        edge = temp1
        node = temp2
        A_e = edge.tocoo()
        A_n = node.tocoo()
        edge_indices = np.mat([A_e.row, A_e.col]).transpose()
        node_indices = np.mat([A_n.row, A_n.col]).transpose()
        H_e = tf.SparseTensor(edge_indices, A_e.data.astype(np.float32), A_e.shape)
        H_n = tf.SparseTensor(node_indices, A_n.data.astype(np.float32), A_n.shape)

        P_d = pd
        D_P_v = P_d.sum(axis=1).reshape(1, -1)
        D_P_e = P_d.sum(axis=0).reshape(1, -1)
        temp1 = (P_d.multiply(1.0 / D_P_e)).transpose()
        temp2 = (P_d.transpose().multiply(1.0 / D_P_v)).transpose()
        pd_edge=temp1
        pd_node=temp2
        A_pde=pd_edge.tocoo()
        A_pdn=pd_node.tocoo()
        pdedge_indices = np.mat([A_pde.row, A_pde.col]).transpose()
        pdnode_indices = np.mat([A_pdn.row, A_pdn.col]).transpose()
        P_e = tf.SparseTensor(pdedge_indices, A_pde.data.astype(np.float32), A_pde.shape)
        P_n = tf.SparseTensor(pdnode_indices, A_pdn.data.astype(np.float32), A_pdn.shape)



#####使用相似度矩阵的
#        self.compound_embeddings=coo_matrix(self.compound_embeddings,dtype=np.float32)
#        self.target_embeddings=coo_matrix(self.target_embeddings,dtype=np.float32)
#        print(type(self.compound_embeddings))
#        H_c = hc 
#        temp1 = H_c.dot(self.compound_embeddings)
#        temp2 = temp1.dot(H_c.transpose())
#        temp2.tocoo()
#        D_hc=temp2.sum(axis=1).reshape(1,-1)
#        print(type(D_hc))
#        A_h = temp2.multiply(1.0/D_hc)
#        A_h = A_h.tocoo()
#        indices = np.mat([A_h.row, A_h.col]).transpose()
#        H_c = tf.SparseTensor(indices, A_h.data.astype(np.float32), A_h.shape)

#        P_d = pd.transpose()
#        temp1 = P_d.dot(self.target_embeddings)
#        temp2 = temp1.dot(P_d.transpose())
#        temp2.tocoo()
#        D_pd=temp2.sum(axis=1).reshape(1,-1)
#        A_pd = temp2.multiply(1.0/D_pd)
#        A_pd = A_pd.tocoo()
#        indices = np.mat([A_pd.row, A_pd.col]).transpose()
#        P_d = tf.SparseTensor(indices, A_pd.data.astype(np.float32), A_pd.shape)


###使用特征向量的
#        self.compound_embeddings=coo_matrix(self.compound_embeddings,dtype=np.float32)
#        self.target_embeddings=coo_matrix(self.target_embeddings,dtype=np.float32)
#        print(type(self.compound_embeddings))
#        H_c = hc 
#        temp1 = H_c.dot(self.compound_embeddings)
#        temp2 = temp1.dot(temp1.transpose())
#        temp2.tocoo()
#        D_hc=temp2.sum(axis=1).reshape(1,-1)
#        print(type(D_hc))
#        A_h = temp2.multiply(1.0/D_hc)
#        A_h = A_h.tocoo()
#        indices = np.mat([A_h.row, A_h.col]).transpose()
#        H_c = tf.SparseTensor(indices, A_h.data.astype(np.float32), A_h.shape)

#        P_d = pd.transpose()
#        temp1 = P_d.dot(self.target_embeddings)
#        temp2 = temp1.dot(temp1.transpose())
#        temp2.tocoo()
#        D_pd=temp2.sum(axis=1).reshape(1,-1)
#        A_pd = temp2.multiply(1.0/D_pd)
#        A_pd = A_pd.tocoo()
#        indices = np.mat([A_pd.row, A_pd.col]).transpose()
#        P_d = tf.SparseTensor(indices, A_pd.data.astype(np.float32), A_pd.shape)




        #Build incidence matrix
        #H_u = hstack([A,A.dot(A.transpose().dot(A))])
#        H_u = A
#        D_u_v = H_u.sum(axis=1).reshape(1,-1)
#        D_u_e = H_u.sum(axis=0).reshape(1,-1)
#        temp1 = (H_u.transpose().multiply(np.sqrt(1.0/D_u_v))).transpose()
#        temp2 = temp1.transpose()
#        A_u = temp1.multiply(1.0/D_u_e).dot(temp2)
#        A_u = A_u.tocoo()
#        indices = np.mat([A_u.row, A_u.col]).transpose()
#        H_u = tf.SparseTensor(indices, A_u.data.astype(np.float32), A_u.shape)

#        H_i = A.transpose()
#        D_i_v = H_i.sum(axis=1).reshape(1,-1)
#        D_i_e = H_i.sum(axis=0).reshape(1,-1)
#        temp1 = (H_i.transpose().multiply(np.sqrt(1.0 / D_i_v))).transpose()
#        temp2 = temp1.transpose()
#        A_i = temp1.multiply(1.0 / D_i_e).dot(temp2)
#        A_i = A_i.tocoo()
#        indices = np.mat([A_i.row, A_i.col]).transpose()
#        H_i = tf.SparseTensor(indices, A_i.data.astype(np.float32), A_i.shape)

        #Build network
        self.isTraining = tf.placeholder(tf.int32)
        self.isTraining = tf.cast(self.isTraining, tf.bool)
        #initializer = tf.contrib.layers.xavier_initializer()
        initializer =tf.keras.initializers.glorot_normal()
        self.n_layer = 5
        self.weights={}
        for i in range(self.n_layer):
            self.weights['layer_%d' %(i+1)] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='JU_%d' % (i + 1))
            self.weights['layer_1_%d' %(i+1)] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='JU_1_%d' % (i + 1))
            self.weights['layer_2_%d' %(i+1)] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='JU_2_%d' % (i + 1))
            self.weights['layer_att_%d' %(i+1)] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='layer_bias_%d' %(i+1))
        for i in range(2):
            self.weights['gating%d' % (i + 1)] = tf.Variable(initializer([self.emb_size, self.emb_size]),
                                                             name='g_W_%d_1' % (i + 1))
            self.weights['gating_bias%d' % (i + 1)] = tf.Variable(initializer([1, self.emb_size]),
                                                                  name='g_W_b_%d_1' % (i + 1))
        if self.use_attr:
            self.weights['attr_proj'] = tf.Variable(initializer([self.attr_matrix.shape[1], self.emb_size]),
                                                    name='attr_proj')
            self.attr_alpha = tf.Variable(1.0, dtype=tf.float32, name='attr_alpha')
            self.attr_matrix_const = tf.constant(self.attr_matrix, dtype=tf.float32)
        if self.use_sim:
            self.sim_alpha = tf.Variable(1.0, dtype=tf.float32, name='sim_alpha')
            self.sim_matrix_const = tf.constant(self.sim_matrix, dtype=tf.float32)
        if self.use_attrch:
            A_inc = self.attr_incidence
            deg_h = np.maximum(A_inc.sum(axis=1, keepdims=True), 1.0)
            deg_l = np.maximum(A_inc.sum(axis=0, keepdims=True), 1.0)
            self.dense_A_e = tf.constant((A_inc / deg_h).astype(np.float32))
            self.dense_A_n = tf.constant((A_inc / deg_l).transpose().astype(np.float32))
            self.attr_node_emb = tf.Variable(initializer([A_inc.shape[1], self.emb_size]),
                                             name='attr_node_emb')
            self.weights['attr_ch_proj'] = tf.Variable(initializer([self.emb_size, self.emb_size]),
                                                       name='attr_ch_proj')
            self.attr_beta = tf.Variable(1.0, dtype=tf.float32, name='attr_beta')
        if self.use_disch:
            D_inc = self.dis_incidence
            deg_dd = np.maximum(D_inc.sum(axis=1, keepdims=True), 1.0)
            deg_dl = np.maximum(D_inc.sum(axis=0, keepdims=True), 1.0)
            self.dense_D_e = tf.constant((D_inc / deg_dd).astype(np.float32))
            self.dense_D_n = tf.constant((D_inc / deg_dl).transpose().astype(np.float32))
            self.dis_node_emb = tf.Variable(initializer([D_inc.shape[1], self.emb_size]),
                                            name='dis_node_emb')
            self.weights['dis_ch_proj'] = tf.Variable(initializer([self.emb_size, self.emb_size]),
                                                      name='dis_ch_proj')
            self.dis_beta = tf.Variable(1.0, dtype=tf.float32, name='dis_beta')
        if self.use_gate:
            for i in range(self.n_layer):
                if self.use_attrch:
                    self.weights['gate_h_%d' % (i + 1)] = tf.Variable(
                        initializer([2 * self.emb_size, self.emb_size]), name='gate_h_%d' % (i + 1))
                    self.weights['gate_h_b_%d' % (i + 1)] = tf.Variable(
                        np.full([1, self.emb_size], 2.0, dtype=np.float32), name='gate_h_b_%d' % (i + 1))
                if self.use_disch:
                    self.weights['gate_d_%d' % (i + 1)] = tf.Variable(
                        initializer([2 * self.emb_size, self.emb_size]), name='gate_d_%d' % (i + 1))
                    self.weights['gate_d_b_%d' % (i + 1)] = tf.Variable(
                        np.full([1, self.emb_size], 2.0, dtype=np.float32), name='gate_d_b_%d' % (i + 1))
        if self.use_typegate:
            if self.use_attrch:
                self.type_beta_h = tf.Variable(np.ones(4, dtype=np.float32), name='type_beta_h')
                self.herb_col_types_const = tf.constant(self.herb_col_types, dtype=tf.int32)
            if self.use_disch:
                self.type_beta_d = tf.Variable(np.ones(3, dtype=np.float32), name='type_beta_d')
                self.dis_col_types_const = tf.constant(self.dis_col_types, dtype=tf.int32)
        if self.use_layeratt:
            self.layer_logits_h = tf.Variable(np.zeros(self.n_layer, dtype=np.float32), name='layer_logits_h')
            self.layer_logits_d = tf.Variable(np.zeros(self.n_layer, dtype=np.float32), name='layer_logits_d')
            self.alpha_h = tf.nn.softmax(self.layer_logits_h) * float(self.n_layer)
            self.alpha_d = tf.nn.softmax(self.layer_logits_d) * float(self.n_layer)
        if self.use_cross:
            self.weights['cross_q'] = tf.Variable(initializer([self.emb_size, 16]), name='cross_q')
            self.weights['cross_k'] = tf.Variable(initializer([self.emb_size, 16]), name='cross_k')
            self.cross_beta = tf.Variable(0.1, dtype=tf.float32, name='cross_beta')
        if self.decoder_mode == 'bilinear':
            self.weights['score_W'] = tf.Variable(initializer([self.emb_size, self.emb_size]),
                                                  name='score_W')
            if self.decoder_bias:
                self.herb_bias = tf.Variable(tf.zeros([self.num_herbs, 1]), name='herb_bias')
                self.dis_bias = tf.Variable(tf.zeros([self.num_diseases, 1]), name='dis_bias')
        if self.use_shared:
            Hs, Ds = self.shared_h, self.shared_d
            h_deg = np.maximum(Hs.sum(axis=1, keepdims=True), 1e-8)
            h_ldeg = np.maximum(Hs.sum(axis=0, keepdims=True), 1e-8)
            d_deg = np.maximum(Ds.sum(axis=1, keepdims=True), 1e-8)
            d_ldeg = np.maximum(Ds.sum(axis=0, keepdims=True), 1e-8)
            self.dense_Hs_e = tf.constant((Hs / h_deg).astype(np.float32))
            self.dense_Hs_n = tf.constant((Hs / h_ldeg).transpose().astype(np.float32))
            self.dense_Ds_e = tf.constant((Ds / d_deg).astype(np.float32))
            self.dense_Ds_n = tf.constant((Ds / d_ldeg).transpose().astype(np.float32))
            self.shared_emb = tf.Variable(initializer([Hs.shape[1], self.emb_size]),
                                          name='shared_emb')
            self.weights['shared_proj'] = tf.Variable(initializer([self.emb_size, self.emb_size]),
                                                      name='shared_proj')
            self.shared_beta_h = tf.Variable(1.0, dtype=tf.float32, name='shared_beta_h')
            self.shared_beta_d = tf.Variable(1.0, dtype=tf.float32, name='shared_beta_d')

        def self_gating(em,channel):
            return tf.multiply(em,tf.nn.sigmoid(tf.matmul(em,self.weights['gating%d' % channel])+self.weights['gating_bias%d' %channel]))

        compound_embeddings = self_gating(self.compound_embeddings,1)

        all_compound_embeddings = [compound_embeddings]

        protein_embeddings = self.protein_embeddings
        all_protein_embeddings = [protein_embeddings]
        all_hc_embeddings=[]
        all_pd_embeddings=[]

        
        dense_H_e=tf.sparse_tensor_to_dense(H_e,validate_indices=False)
        dense_H_n=tf.sparse_tensor_to_dense(H_n,validate_indices=False)
        dense_P_e=tf.sparse_tensor_to_dense(P_e,validate_indices=False)
        dense_P_n=tf.sparse_tensor_to_dense(P_n,validate_indices=False)
        attr_node_emb = self.attr_node_emb if self.use_attrch else None
        dis_node_emb = self.dis_node_emb if self.use_disch else None
        shared_emb = self.shared_emb if self.use_shared else None
        for i in range(self.n_layer):


            new_hc_edge=tf.matmul(dense_H_e,compound_embeddings,a_is_sparse = True)
            new_compound_embeddings = tf.matmul(dense_H_n,new_hc_edge,a_is_sparse = True)
            if self.use_sim:
                new_hc_edge = new_hc_edge + self.sim_alpha * tf.matmul(self.sim_matrix_const, new_hc_edge)
            if self.use_attrch:
                if self.use_typegate:
                    scale_h = tf.gather(self.type_beta_h, self.herb_col_types_const)
                    new_attr_edge = tf.matmul(self.dense_A_e * scale_h, attr_node_emb, a_is_sparse=True)
                else:
                    new_attr_edge = tf.matmul(self.dense_A_e, attr_node_emb, a_is_sparse=True)
                new_attr_node = tf.matmul(self.dense_A_n, new_attr_edge, a_is_sparse=True)
                attr_node_emb = tf.nn.leaky_relu(tf.matmul(new_attr_node, self.weights['attr_ch_proj'])) + attr_node_emb
                attr_node_emb = tf.math.l2_normalize(attr_node_emb, axis=1)
                if self.use_gate:
                    g_h = tf.nn.sigmoid(tf.matmul(tf.concat([new_hc_edge, new_attr_edge], axis=1),
                                                  self.weights['gate_h_%d' % (i + 1)]) + self.weights['gate_h_b_%d' % (i + 1)])
                    self.gate_h_last = g_h
                    new_hc_edge = g_h * new_hc_edge + (1.0 - g_h) * new_attr_edge
                else:
                    new_hc_edge = new_hc_edge + self.attr_beta * new_attr_edge
            new_pd_edge=tf.matmul(dense_P_e,protein_embeddings,a_is_sparse = True)
            new_protein_embeddings = tf.matmul(dense_P_n,new_pd_edge,a_is_sparse = True)
            if self.use_disch:
                if self.use_typegate:
                    scale_d = tf.gather(self.type_beta_d, self.dis_col_types_const)
                    new_dis_edge = tf.matmul(self.dense_D_e * scale_d, dis_node_emb, a_is_sparse=True)
                else:
                    new_dis_edge = tf.matmul(self.dense_D_e, dis_node_emb, a_is_sparse=True)
                new_dis_node = tf.matmul(self.dense_D_n, new_dis_edge, a_is_sparse=True)
                dis_node_emb = tf.nn.leaky_relu(tf.matmul(new_dis_node, self.weights['dis_ch_proj'])) + dis_node_emb
                dis_node_emb = tf.math.l2_normalize(dis_node_emb, axis=1)
                if self.use_gate:
                    g_d = tf.nn.sigmoid(tf.matmul(tf.concat([new_pd_edge, new_dis_edge], axis=1),
                                                  self.weights['gate_d_%d' % (i + 1)]) + self.weights['gate_d_b_%d' % (i + 1)])
                    self.gate_d_last = g_d
                    new_pd_edge = g_d * new_pd_edge + (1.0 - g_d) * new_dis_edge
                else:
                    new_pd_edge = new_pd_edge + self.dis_beta * new_dis_edge
            if self.use_shared:
                new_h_agg = tf.matmul(self.dense_Hs_e, shared_emb, a_is_sparse=True)
                new_d_agg = tf.matmul(self.dense_Ds_e, shared_emb, a_is_sparse=True)
                shared_node = tf.matmul(self.dense_Hs_n, new_h_agg, a_is_sparse=True) \
                    + tf.matmul(self.dense_Ds_n, new_d_agg, a_is_sparse=True)
                shared_emb = tf.nn.leaky_relu(tf.matmul(shared_node, self.weights['shared_proj'])) + shared_emb
                shared_emb = tf.math.l2_normalize(shared_emb, axis=1)
                new_hc_edge = new_hc_edge + self.shared_beta_h * tf.math.l2_normalize(new_h_agg, axis=1)
                new_pd_edge = new_pd_edge + self.shared_beta_d * tf.math.l2_normalize(new_d_agg, axis=1)

            compound_embeddings =tf.nn.leaky_relu(tf.matmul(new_compound_embeddings,self.weights['layer_%d' %(i+1)])+ compound_embeddings)

            protein_embeddings = tf.nn.leaky_relu(tf.matmul(new_protein_embeddings,self.weights['layer_1_%d' %(i+1)])+ protein_embeddings)

            compound_embeddings = tf.math.l2_normalize(compound_embeddings,axis=1)
            protein_embeddings = tf.math.l2_normalize(protein_embeddings,axis=1)
            new_hc_edge=tf.math.l2_normalize(new_hc_edge,axis=1)
            new_pd_edge=tf.math.l2_normalize(new_pd_edge,axis=1)


            all_compound_embeddings+=[compound_embeddings]
            all_protein_embeddings+=[protein_embeddings]
            all_hc_embeddings+=[new_hc_edge]
            all_pd_embeddings+=[new_pd_edge]


        compound_embeddings = tf.reduce_sum(all_compound_embeddings,axis=0)
        protein_embeddings = tf.reduce_sum(all_protein_embeddings, axis=0)
        if self.use_layeratt:
            hc_edge = tf.reduce_sum(tf.stack(all_hc_embeddings, axis=0) * tf.reshape(self.alpha_h, [self.n_layer, 1, 1]), axis=0)
            pd_edge = tf.reduce_sum(tf.stack(all_pd_embeddings, axis=0) * tf.reshape(self.alpha_d, [self.n_layer, 1, 1]), axis=0)
        else:
            hc_edge=tf.reduce_sum(all_hc_embeddings,axis=0)
            pd_edge=tf.reduce_sum(all_pd_embeddings,axis=0)
        if self.use_cross:
            def _pack_labels(incidence, k):
                ids = np.zeros((incidence.shape[0], k), dtype=np.int32)
                mask = np.zeros((incidence.shape[0], k), dtype=np.float32)
                max_n = 0
                for i in range(incidence.shape[0]):
                    cols = np.where(incidence[i] > 0)[0]
                    max_n = max(max_n, len(cols))
                    n = min(len(cols), k)
                    ids[i, :n] = cols[:n]
                    mask[i, :n] = 1.0
                assert max_n <= k, 'max label count %d > pad %d' % (max_n, k)
                return ids, mask
            self.herb_lab_ids, self.herb_lab_mask = _pack_labels(self.attr_incidence, 16)
            self.dis_lab_ids, self.dis_lab_mask = _pack_labels(self.dis_incidence, 16)
            self.final_attr_edge = new_attr_edge
            self.final_dis_edge = new_dis_edge
            self.herb_lab_pack = tf.gather(self.attr_node_emb, tf.constant(self.herb_lab_ids))
            self.dis_lab_pack = tf.gather(self.dis_node_emb, tf.constant(self.dis_lab_ids))
            self.herb_lab_mask_c = tf.constant(self.herb_lab_mask)
            self.dis_lab_mask_c = tf.constant(self.dis_lab_mask)

            def _attend(q_src, kv_pack, kv_mask):
                q = tf.matmul(q_src, self.weights['cross_q'])
                K = tf.matmul(kv_pack, self.weights['cross_k'])
                sc = tf.einsum('bk,bjk->bj', q, K) * 0.25
                sc = sc + (1.0 - kv_mask) * -1e9
                sc = sc - tf.reduce_max(sc, axis=1, keepdims=True)
                a = tf.exp(sc)
                a = a / tf.reduce_sum(a, axis=1, keepdims=True)
                return tf.einsum('bj,bjk->bk', a, kv_pack), a

            c_hd, self.a_hd = _attend(tf.gather(self.final_attr_edge, self.u_idx),
                                      tf.gather(self.dis_lab_pack, self.v_idx),
                                      tf.gather(self.dis_lab_mask_c, self.v_idx))
            ea = tf.gather(self.final_attr_edge, self.u_idx) + c_hd
            if self.cross_bi:
                c_dh, self.a_dh = _attend(tf.gather(self.final_dis_edge, self.v_idx),
                                          tf.gather(self.herb_lab_pack, self.u_idx),
                                          tf.gather(self.herb_lab_mask_c, self.u_idx))
                et = tf.gather(self.final_dis_edge, self.v_idx) + c_dh
            else:
                self.a_dh = None
                et = tf.gather(self.final_dis_edge, self.v_idx)
            self.cross_term = tf.reduce_sum(ea * et, axis=1)
        if self.use_attr:
            hc_edge = hc_edge + self.attr_alpha * tf.matmul(self.attr_matrix_const, self.weights['attr_proj'])


        self.neg_idx = tf.placeholder(tf.float32, name="neg_holder")

        self.neg_disease_embedding = tf.convert_to_tensor(self.neg_idx,dtype=tf.float32)
        #self.neg_disease_embedding = tf.nn.embedding_lookup(tf.convert_to_tensor(A.toarray(),dtype=tf.float32), self.u_idx)

        self.final_iembedding = protein_embeddings
        self.final_uembedding = compound_embeddings
        self.final_hcedge=hc_edge
        self.final_pdedge=pd_edge

        self.u_embedding = tf.nn.embedding_lookup(self.final_hcedge, self.u_idx)
        self.v_embedding = tf.nn.embedding_lookup(self.final_pdedge, self.v_idx)
        #self.v_embedding = self.final_pdedge

    def trainModel(self):

	#quanjujiaocha
        #sigmoid_output=tf.sigmoid(tf.matmul(self.u_embedding, self.v_embedding, transpose_b=True))
        #y=tf.reduce_sum(tf.multiply(self.neg_disease_embedding,tf.log(sigmoid_output))+tf.multiply((1-self.neg_disease_embedding),tf.log(1-sigmoid_output)),1)

	#jiaochashang
        if self.decoder_mode == 'bilinear':
            logits = tf.reduce_sum(tf.matmul(self.u_embedding, self.weights['score_W']) * self.v_embedding, axis=1)
        else:
            logits=tf.reduce_sum(tf.multiply(self.u_embedding, self.v_embedding),1)
        if self.use_cross:
            logits = logits + self.cross_beta * self.cross_term
        if self.decoder_bias:
            logits = logits + tf.gather(self.herb_bias, self.u_idx) + tf.gather(self.dis_bias, self.v_idx)
        #print("loss compute")
        #print(logits)
        #print(self.neg_disease_embedding)
        y=tf.nn.sigmoid_cross_entropy_with_logits(labels=self.neg_disease_embedding, logits=logits)


        reg_loss = 0
        for key in self.weights:
            reg_loss += 0.001*tf.nn.l2_loss(self.weights[key])
        reg_loss += self.regU * (tf.nn.l2_loss(self.final_hcedge) + tf.nn.l2_loss(self.final_pdedge))

        loss = tf.reduce_sum(y)+reg_loss
        opt = tf.train.AdamOptimizer(self.lRate)
        train = opt.minimize(loss)
        init = tf.global_variables_initializer()
        self.sess.run(init)
        if self.patience:
            rng = random.Random(42)
            full_data = self.data.trainingData[:]
            rng.shuffle(full_data)
            n_val = int(self.val_frac * len(full_data))
            val_data = full_data[:n_val]
            self.data.trainingData = full_data[n_val:]
            self.train_size = len(self.data.trainingData)
            val_h = [self.data.herb[e[0]] for e in val_data]
            val_d = [self.data.disease[e[1]] for e in val_data]
            val_y = np.array([float(e[2]) for e in val_data])
            from sklearn.metrics import roc_auc_score
        best_auc, best_u, best_i, bad = -1.0, None, None, 0
        for epoch in range(self.maxEpoch):
            for n, batch in enumerate(self.next_batch_pairwise()):
                herb_idx, i_idx, j_idx = batch
                _, l = self.sess.run([train, loss],
                                feed_dict={self.u_idx: herb_idx, self.neg_idx: j_idx, self.v_idx: i_idx,self.isTraining:1})
                print('training:', epoch + 1, 'batch', n, 'loss:', l)
            if self.patience:
                u_ep, i_ep = self.sess.run([self.final_hcedge, self.final_pdedge], feed_dict={self.isTraining:0})
                va = roc_auc_score(val_y, np.sum(u_ep[val_h] * i_ep[val_d], axis=1))
                print('epoch %d val_auc %.4f (best %.4f)' % (epoch + 1, va, max(best_auc, va)))
                if va > best_auc:
                    best_auc, best_u, best_i, bad = va, u_ep, i_ep, 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        print('early stop at epoch %d, best val_auc %.4f' % (epoch + 1, best_auc))
                        break
        if best_u is not None:
            self.u, self.i = best_u, best_i
            self.weight = self.sess.run(self.weights, feed_dict={self.isTraining:0})
        else:
            self.u,self.i,self.weight=self.sess.run([self.final_hcedge,self.final_pdedge,self.weights],feed_dict={self.isTraining:0})
        if self.decoder_bias:
            self.herb_bias_val, self.dis_bias_val = self.sess.run([self.herb_bias, self.dis_bias])
        if self.use_cross:
            self.cross_beta_val = float(self.sess.run(self.cross_beta))
            self.fa_v, self.fd_v = self.sess.run([self.final_attr_edge, self.final_dis_edge])
            self.hb_v, self.db_v = self.sess.run([self.herb_lab_pack, self.dis_lab_pack])
            self.hm_v, self.dm_v = self.herb_lab_mask, self.dis_lab_mask
        if self.use_gate:
            gm = {}
            if self.use_attrch:
                gm['herb_keep_HC'] = round(float(np.mean(self.sess.run(self.gate_h_last))), 4)
            if self.use_disch:
                gm['disease_keep_PD'] = round(float(np.mean(self.sess.run(self.gate_d_last))), 4)
            print('gate means (higher = keep main channel):', gm)
            gateTime = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
            if self.use_attrch:
                np.savetxt('./results/gate_herb'+gateTime+'.txt', self.sess.run(self.gate_h_last))
            if self.use_disch:
                np.savetxt('./results/gate_disease'+gateTime+'.txt', self.sess.run(self.gate_d_last))
        if self.use_typegate:
            tb = {}
            if self.use_attrch:
                tb['herb_P/M/U/T'] = [round(float(x), 3) for x in self.sess.run(self.type_beta_h)]
            if self.use_disch:
                tb['disease_B/J/Z'] = [round(float(x), 3) for x in self.sess.run(self.type_beta_d)]
            print('type betas (1.0 = neutral):', tb)
        if self.use_layeratt:
            la = {}
            la['herb_L1-L5'] = [round(float(x), 3) for x in self.sess.run(self.alpha_h)]
            la['disease_L1-L5'] = [round(float(x), 3) for x in self.sess.run(self.alpha_d)]
            print('layer attention (1.0 = uniform):', la)
        currentTime = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
        np.savetxt('./results/herbedgeDHCN_herb_embedding'+currentTime+'.txt',self.u)
        np.savetxt('./results/diseaseedgeDHCN_disease_embedding'+currentTime+'.txt',self.i)
        # Clean up TensorFlow resources to prevent memory accumulation across folds
        self.sess.close()
        tf.reset_default_graph()
        print('Session closed and graph reset for fold %s' % self.foldInfo)
    def predictForRanking(self):
        print('hghdapredict----------------------------------------------------------------------------')
        if self.decoder_mode == 'bilinear':
            scores = self.u.dot(self.weight['score_W']).dot(self.i.transpose())
        else:
            scores = self.u.dot(self.i.transpose())
        if self.use_cross:
            beta = self.cross_beta_val
            Wq = self.weight['cross_q']
            Wk = self.weight['cross_k']
            Ea = self.fa_v
            Et = self.fd_v
            db = self.db_v
            dm = self.dm_v
            hb = self.hb_v
            hm = self.hm_v

            def _sm(sc):
                sc = sc - sc.max(axis=1, keepdims=True)
                e = np.exp(sc)
                return e / e.sum(axis=1, keepdims=True)

            K_all = db @ Wk  # [1329,16,16]
            if self.cross_bi:
                q2_all = Et @ Wq  # [1329,16]
            for h in range(self.u.shape[0]):
                q = Ea[h] @ Wq  # [16]
                sc = (K_all * q[None, None, :]).sum(-1) * 0.25 + (dm - 1.0) * 1e9
                c_hd = np.einsum('dj,djk->dk', _sm(sc), db)
                ea = Ea[h][None, :] + c_hd
                if self.cross_bi:
                    Kh = hb[h] @ Wk  # [16,16]
                    sc2 = (q2_all[:, None, :] * Kh[None, :, :]).sum(-1) * 0.25 + (hm[h] - 1.0) * 1e9
                    c_dh = _sm(sc2) @ hb[h]  # [1329,64]
                    et = Et + c_dh
                else:
                    et = Et
                scores[h] = scores[h] + beta * (ea * et).sum(axis=1)
        if self.decoder_bias:
            scores = scores + self.herb_bias_val.reshape(-1, 1) + self.dis_bias_val.reshape(1, -1)
        return scores
