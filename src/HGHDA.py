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
        self.use_elem = False
        self.elem_rand = False
        if self.config.contains('elem.enhance.setup'):
            eopt = OptionConf(self.config['elem.enhance.setup'])
            self.use_elem = eopt.isMainOn()
            self.elem_rand = eopt.contains('-rand')
        if self.use_elem and not self.use_disch:
            print('elem.enhance.setup requires disease.attrchannel.setup; disabled')
            self.use_elem = False
        self.use_ppi = False
        self.ppi_gamma_init = 0.1
        self.ppi_file = 'ppi_human_string_700.npz'
        if self.config.contains('ppi.setup'):
            popt = OptionConf(self.config['ppi.setup'])
            self.use_ppi = popt.isMainOn()
            if popt.contains('-file'):
                self.ppi_file = popt['-file']
            if popt.contains('-gamma'):
                self.ppi_gamma_init = float(popt['-gamma'])
        if self.use_ppi and not self.use_disch:
            print('ppi.setup requires disease.attrchannel.setup; disabled')
            self.use_ppi = False
        self.use_pu = False
        self.pu_pi = 0.01
        self.pu_ratio = 3
        self.pu_pi_mode = 'fixed'
        self.pu_pi_mult = 1.0
        if self.config.contains('pu.setup'):
            pu_opt = OptionConf(self.config['pu.setup'])
            self.use_pu = pu_opt.isMainOn()
            if pu_opt.contains('-pi'):
                self.pu_pi = float(pu_opt['-pi'])
            if pu_opt.contains('-u_ratio'):
                self.pu_ratio = int(pu_opt['-u_ratio'])
            if pu_opt.contains('-pi_mode'):
                self.pu_pi_mode = pu_opt['-pi_mode']
            if pu_opt.contains('-pi_mult'):
                self.pu_pi_mult = float(pu_opt['-pi_mult'])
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
        if self.use_ppi:
            keep = np.zeros(self.num_diseases, dtype=np.float32)
            for e in self.data.trainingData:
                d = self.data.disease.get(e[1])
                if d is not None:
                    keep[d] = 1.0
            temp2 = temp2.multiply(keep.reshape(1, -1)).tocsr()
            rs = np.maximum(np.asarray(temp2.sum(axis=1)).ravel(), 1e-8)
            temp2 = temp2.multiply((1.0 / rs).reshape(-1, 1)).tocsr()
            print('strict cold: protein updates (P_n) restricted to %d training diseases of fold %s'
                  % (int(keep.sum()), self.foldInfo))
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
            if self.use_elem:
                mat_name = 'disease_label_element_rand.txt' if self.elem_rand else 'disease_label_element.txt'
                TE = np.loadtxt(os.path.join(dataDir(self.config), mat_name), dtype=np.float32)
                assert TE.shape[0] == D_inc.shape[1], 'element matrix rows %d != %d' % (TE.shape[0], D_inc.shape[1])
                tdeg = np.maximum(TE.sum(axis=1, keepdims=True), 1.0)
                self.dense_TE = tf.constant((TE / tdeg).astype(np.float32))
                e_names = [l.rstrip('\n').split('\t')[2] for l in open(
                    os.path.join(dataDir(self.config), 'element_vocab.txt'), encoding='utf-8')]
                eidx = {n: i for i, n in enumerate(e_names)}
                ELEM_CHILD_PARENT = {'qi-deficiency': 'deficiency', 'blood-deficiency': 'deficiency',
                                     'yin-deficiency': 'deficiency', 'yang-deficiency': 'deficiency',
                                     'blood-stasis': 'stasis'}  # mirror of frozen ontology in decompose_tcm_labels.py
                H = np.zeros((len(e_names), len(e_names)), dtype=np.float32)
                for c, p in ELEM_CHILD_PARENT.items():
                    if c in eidx and p in eidx:
                        H[eidx[p], eidx[c]] = 1.0
                self.dense_He = tf.constant((H / np.maximum(H.sum(axis=1, keepdims=True), 1.0)).astype(np.float32))
                self.element_emb = tf.Variable(initializer([len(e_names), self.emb_size]), name='element_emb')
                self.weights['W_elem'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='W_elem')
                self.dis_node_emb_raw = tf.Variable(initializer([D_inc.shape[1], self.emb_size]), name='dis_node_emb_raw')
                elem_lvl = tf.math.l2_normalize(tf.matmul(self.dense_He, self.element_emb), axis=1)
                elem_msg = tf.matmul(self.dense_TE, elem_lvl)
                enhanced = tf.math.l2_normalize(
                    self.dis_node_emb_raw + 0.1 * tf.nn.relu(tf.matmul(elem_msg, self.weights['W_elem'])), axis=1)
                self.dis_node_emb = tf.Variable(enhanced, name='dis_node_emb')
            else:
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
        if self.use_ppi:
            ppi = np.load(os.path.join(dataDir(self.config), self.ppi_file))
            ind = np.stack([ppi['row'], ppi['col']], axis=1).astype(np.int64)
            self.A_ppi = tf.SparseTensor(tf.constant(ind), tf.constant(ppi['data'].astype(np.float32)),
                                         [int(ppi['shape'][0]), int(ppi['shape'][1])])
            self.weights['W_PPI'] = tf.Variable(initializer([self.emb_size, self.emb_size]), name='W_PPI')
            self.gamma_ppi = tf.Variable(self.ppi_gamma_init, dtype=tf.float32, name='gamma_ppi')
            ppi_msg = tf.sparse_tensor_dense_matmul(self.A_ppi, tf.matmul(protein_embeddings, self.weights['W_PPI']))
            protein_embeddings = tf.math.l2_normalize(
                protein_embeddings + self.gamma_ppi * tf.nn.leaky_relu(ppi_msg), axis=1)
            print('PPI residual once: nnz=%d, gamma_init=%.2f' % (len(ppi['data']), self.ppi_gamma_init))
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
        if self.use_attr:
            hc_edge = hc_edge + self.attr_alpha * tf.matmul(self.attr_matrix_const, self.weights['attr_proj'])


        self.neg_idx = tf.placeholder(tf.float32, name="neg_holder")
        self.pu_n_pos = tf.placeholder(tf.int32, shape=(), name='pu_n_pos')

        self.neg_disease_embedding = tf.convert_to_tensor(self.neg_idx,dtype=tf.float32)
        #self.neg_disease_embedding = tf.nn.embedding_lookup(tf.convert_to_tensor(A.toarray(),dtype=tf.float32), self.u_idx)

        self.final_iembedding = protein_embeddings
        self.final_uembedding = compound_embeddings
        self.final_hcedge=hc_edge
        self.final_pdedge=pd_edge

        self.u_embedding = tf.nn.embedding_lookup(self.final_hcedge, self.u_idx)
        self.v_embedding = tf.nn.embedding_lookup(self.final_pdedge, self.v_idx)
        #self.v_embedding = self.final_pdedge

    def next_batch_pu(self):
        """PU sampler: B known positives from trainingData + ratio*B unlabeled pairs.

        U is sampled uniformly from the herb x disease universe, excluding only
        training positives (pos_keys from self.data.trainingData). Test labels
        are never read. RNG is seeded once per fold (42) and kept across epochs
        so each epoch draws fresh U pairs while staying reproducible. Yields
        (u_idx list, v_idx list, n_pos) with positives first (len = n_pos).
        """
        if getattr(self, '_pu_rng', None) is None:
            self._pu_rng = np.random.RandomState(42)
        rng = self._pu_rng
        # 仅取训练折中 rating>0 的已知正例；折内合成负样本（来自 negativehdlist）
        # 在 PU 模式下完全不参与训练，只用于与 PU0 保持一致的测试协议
        pairs = np.array([[self.data.herb[e[0]], self.data.disease[e[1]]]
                          for e in self.data.trainingData if float(e[2]) > 0],
                         dtype=np.int64)
        nd = self.num_diseases
        pos_keys = set(int(nd * a + b) for a, b in pairs)
        n = len(pairs)
        order = rng.permutation(n)
        for s in range(0, n, self.batch_size):
            idx = order[s:s + self.batch_size]
            n_pos = len(idx)
            p_u = pairs[idx, 0].tolist()
            p_v = pairs[idx, 1].tolist()
            nU = n_pos * self.pu_ratio
            uu = rng.randint(0, self.num_herbs, nU).tolist()
            uv = rng.randint(0, nd, nU).tolist()
            for k in range(nU):
                while int(nd * uu[k] + uv[k]) in pos_keys:
                    uu[k] = int(rng.randint(0, self.num_herbs))
                    uv[k] = int(rng.randint(0, nd))
            yield p_u + uu, p_v + uv, n_pos

    def trainModel(self):

	#quanjujiaocha
        #sigmoid_output=tf.sigmoid(tf.matmul(self.u_embedding, self.v_embedding, transpose_b=True))
        #y=tf.reduce_sum(tf.multiply(self.neg_disease_embedding,tf.log(sigmoid_output))+tf.multiply((1-self.neg_disease_embedding),tf.log(1-sigmoid_output)),1)

	#jiaochashang
        if self.decoder_mode == 'bilinear':
            logits = tf.reduce_sum(tf.matmul(self.u_embedding, self.weights['score_W']) * self.v_embedding, axis=1)
        else:
            logits=tf.reduce_sum(tf.multiply(self.u_embedding, self.v_embedding),1)
        if self.decoder_bias:
            logits = logits + tf.gather(self.herb_bias, self.u_idx) + tf.gather(self.dis_bias, self.v_idx)
        if self.use_pu:
            n_train_pos = sum(1 for e in self.data.trainingData if float(e[2]) > 0)
            pi_lb = n_train_pos / float(self.num_herbs * self.num_diseases)
            if self.pu_pi_mode == 'train_lower_bound':
                self.pu_pi_eff = min(self.pu_pi_mult * pi_lb, 0.20)
            else:
                self.pu_pi_eff = self.pu_pi
            print('[%s] PU pi_eff=%.6f (mode=%s mult=%.2f train_pos=%d dim=%dx%d pi_lb=%.6f)'
                  % (getattr(self, 'foldInfo', '[?]'), self.pu_pi_eff, self.pu_pi_mode,
                     self.pu_pi_mult, n_train_pos, self.num_herbs, self.num_diseases, pi_lb))
            n_pos = self.pu_n_pos
            z_p = tf.slice(logits, [0], [n_pos])
            z_u = tf.slice(logits, [n_pos], [-1])
            R_pos = tf.reduce_mean(tf.nn.softplus(-z_p))
            R_pneg = tf.reduce_mean(tf.nn.softplus(z_p))
            R_uneg = tf.reduce_mean(tf.nn.softplus(z_u))
            neg_risk = R_uneg - self.pu_pi_eff * R_pneg
            r_clip = tf.maximum(0.0, neg_risk)
            pu_risk = self.pu_pi_eff * R_pos + r_clip
            pu_loss = tf.cast(n_pos, tf.float32) * pu_risk
        else:
            #print("loss compute")
            #print(logits)
            #print(self.neg_disease_embedding)
            y=tf.nn.sigmoid_cross_entropy_with_logits(labels=self.neg_disease_embedding, logits=logits)


        reg_loss = 0
        for key in self.weights:
            reg_loss += 0.001*tf.nn.l2_loss(self.weights[key])
        reg_loss += self.regU * (tf.nn.l2_loss(self.final_hcedge) + tf.nn.l2_loss(self.final_pdedge))

        if self.use_pu:
            loss = pu_loss + reg_loss
        else:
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
        fd_eval = {self.isTraining: 0}
        for epoch in range(self.maxEpoch):
            batches = self.next_batch_pu() if self.use_pu else self.next_batch_pairwise()
            for n, batch in enumerate(batches):
                if self.use_pu:
                    herb_idx, i_idx, n_pos = batch
                    _, l, rp, rpn, run, rc = self.sess.run(
                        [train, loss, R_pos, R_pneg, R_uneg, r_clip],
                        feed_dict={self.u_idx: herb_idx, self.v_idx: i_idx,
                                   self.pu_n_pos: n_pos, self.isTraining: 1})
                    if n % 5 == 0:
                        print('PU ep%d b%d npos %d loss %.4f | R_pos %.4f R_pneg %.4f R_uneg %.4f clip %.4f'
                              % (epoch + 1, n, n_pos, l, rp, rpn, run, rc))
                else:
                    herb_idx, i_idx, j_idx = batch
                    _, l = self.sess.run([train, loss],
                                feed_dict={self.u_idx: herb_idx, self.neg_idx: j_idx, self.v_idx: i_idx,self.isTraining:1})
                    print('training:', epoch + 1, 'batch', n, 'loss:', l)
            if self.patience:
                u_ep, i_ep = self.sess.run([self.final_hcedge, self.final_pdedge], feed_dict=fd_eval)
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
            self.weight = self.sess.run(self.weights, feed_dict=fd_eval)
        else:
            self.u,self.i,self.weight=self.sess.run([self.final_hcedge,self.final_pdedge,self.weights],feed_dict=fd_eval)
        if self.decoder_bias:
            self.herb_bias_val, self.dis_bias_val = self.sess.run([self.herb_bias, self.dis_bias], feed_dict=fd_eval)
        if self.use_gate:
            gm = {}
            if self.use_attrch:
                gm['herb_keep_HC'] = round(float(np.mean(self.sess.run(self.gate_h_last, feed_dict=fd_eval))), 4)
            if self.use_disch:
                gm['disease_keep_PD'] = round(float(np.mean(self.sess.run(self.gate_d_last, feed_dict=fd_eval))), 4)
            print('gate means (higher = keep main channel):', gm)
            gateTime = strftime("%Y-%m-%d %H-%M-%S", localtime(time()))
            if self.use_attrch:
                np.savetxt('./results/gate_herb'+gateTime+'.txt', self.sess.run(self.gate_h_last, feed_dict=fd_eval))
            if self.use_disch:
                np.savetxt('./results/gate_disease'+gateTime+'.txt', self.sess.run(self.gate_d_last, feed_dict=fd_eval))
        if self.use_typegate:
            tb = {}
            if self.use_attrch:
                tb['herb_P/M/U/T'] = [round(float(x), 3) for x in self.sess.run(self.type_beta_h, feed_dict=fd_eval)]
            if self.use_disch:
                tb['disease_B/J/Z'] = [round(float(x), 3) for x in self.sess.run(self.type_beta_d, feed_dict=fd_eval)]
            print('type betas (1.0 = neutral):', tb)
        if self.use_layeratt:
            la = {}
            la['herb_L1-L5'] = [round(float(x), 3) for x in self.sess.run(self.alpha_h, feed_dict=fd_eval)]
            la['disease_L1-L5'] = [round(float(x), 3) for x in self.sess.run(self.alpha_d, feed_dict=fd_eval)]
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
        if self.decoder_bias:
            scores = scores + self.herb_bias_val.reshape(-1, 1) + self.dis_bias_val.reshape(1, -1)
        return scores
