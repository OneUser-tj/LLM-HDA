import os.path
from os import makedirs,remove
from re import compile,findall,split
from .config import OptionConf,dataDir
import random
class FileIO(object):
    def __init__(self):
        pass

    @staticmethod
    def writeFile(dir,file,content,op = 'w'):
        if not os.path.exists(dir):
            os.makedirs(dir)
        with open(dir+file,op) as f:
            f.writelines(content)

    @staticmethod
    def deleteFile(filePath):
        if os.path.exists(filePath):
            remove(filePath)

    @staticmethod
    def loadDataSet(conf, file, bTest=False):
        trainingData = []
        testData = []
        ratingConfig = OptionConf(conf['ratings.setup'])
        if not bTest:
            print('loading training data...')
        else:
            print('loading test data...')
        with open(file) as f:
            ratings = f.readlines()
        # ignore the headline
        if ratingConfig.contains('-header'):
            ratings = ratings[1:]
        # order of the columns
        order = ratingConfig['-columns'].strip().split()
        delim = ' |,|\t'
        if ratingConfig.contains('-delim'):
            delim=ratingConfig['-delim']
        for lineNo, line in enumerate(ratings):
            hda = split(delim,line.strip())
            if not bTest and len(order) < 2:
                print('The rating file is not in a correct format. Error: Line num %d' % lineNo)
                exit(-1)
            try:
                herbId = hda[int(order[0])]
                diseaseId = hda[int(order[1])]
                if len(order)<3:
                    rating = 1 #default value
                else:
                    rating  = hda[int(order[2])]
            except ValueError:
                print('Error! Have you added the option -header to the rating.setup?')
                exit(-1)
            if bTest:
                testData.append([herbId, diseaseId, float(rating)])
            else:
                trainingData.append([herbId, diseaseId, float(rating)])

        with open(dataDir(conf)+'/negativehdlist.txt') as f:
            ratings = f.readlines()
        # ignore the headline
        if ratingConfig.contains('-header'):
            ratings = ratings[1:]
        # order of the columns
        order = ratingConfig['-columns'].strip().split()
        delim = ' |,|\t'
        if ratingConfig.contains('-delim'):
            delim=ratingConfig['-delim']
        # 负样本数量与正样本数量相同（1:1比例）
        # PU 模式（pu.setup=on）不改动此处：整集负采样保持与 PU0 完全一致，
        # 保证 5 折划分与测试集负样本逐条相同；PU 侧只在模型采样器里忽略训练负样本
        n_positive = len(trainingData)
        # 用独立种子的 Random 抽取负样本，保证每次运行抽到完全相同的负样本；
        # 种子优先级：-negseed > -seed > 默认 42。-negseed 与冷启动分折种子（-seed）
        # 相互独立，用于在固定折划分的前提下更换负样本批次
        seed = 42
        if conf.contains('evaluation.setup'):
            evaluation = OptionConf(conf['evaluation.setup'])
            if evaluation.contains('-negseed'):
                seed = int(evaluation['-negseed'])
            elif evaluation.contains('-seed'):
                seed = int(evaluation['-seed'])
        rng = random.Random(seed)
        new_ratings = rng.sample(ratings, min(n_positive, len(ratings)))

        for lineNo, line in enumerate(new_ratings):
            hda = split(delim,line.strip())
            if not bTest and len(order) < 2:
                print('The rating file is not in a correct format. Error: Line num %d' % lineNo)
                exit(-1)
            try:
                herbId = hda[int(order[0])]
                diseaseId = hda[int(order[1])]
                if len(order)<3:
                    rating = 0 #default value
                else:
                    rating  = hda[int(order[2])]
            except ValueError:
                print('Error! Have you added the option -header to the rating.setup?')
                exit(-1)
            if bTest:
                testData.append([herbId, diseaseId, float(rating)])
            else:
                trainingData.append([herbId, diseaseId, float(rating)])
        
        if bTest:
            return testData
        else:
            return trainingData

    @staticmethod
    def loadHerbList(filepath):
        herbList = []
        with open(filepath) as f:
            for line in f:
                herbList.append(line.strip().split()[0])
        return herbList




