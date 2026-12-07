"""Inductive classical MI pipelines. Inputs are microvolts."""
import numpy as np
from scipy.linalg import eigh
from scipy.signal import butter, sosfiltfilt
from sklearn.covariance import ledoit_wolf
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
from pyriemann.transfer import TLCenter, TLScale, TLRotate, encode_domains


def bank_covariances(wide, low):
    sos = butter(4, [low, low+4], btype="bandpass", fs=160, output="sos")
    for start in range(0, len(wide), 32):
        samples = sosfiltfilt(sos, wide[start:start+32], axis=-1)
        samples -= samples.mean(axis=-1, keepdims=True)
        cov = samples @ samples.transpose(0,2,1)
        yield cov / np.maximum(np.trace(cov,axis1=1,axis2=2)[:,None,None],1e-15)


def fbcsp_features(sw, sy, tw, seed):
    source, target = [], []
    for low in range(4,40,4):
        blocks = np.concatenate(list(bank_covariances(sw,low)))
        classes = np.unique(sy)
        ridge = 1e-6 * np.eye(sw.shape[1]) / sw.shape[1]
        columns = []
        for label in (classes[:1] if len(classes)==2 else classes):
            pos, rest = blocks[sy==label].mean(0), blocks[sy!=label].mean(0)
            _, vectors = eigh(pos+ridge, pos+rest+2*ridge)
            columns.append(vectors[:,[0,1,-2,-1]])
        filters = np.concatenate(columns,axis=1)
        def project(c):
            power = np.einsum("di,ndk,ki->ni",filters,c,filters,optimize=True)
            return np.log(np.maximum(power,1e-15)/np.maximum(power.sum(axis=1,keepdims=True),1e-15))
        source.append(project(blocks))
        target.append(np.concatenate([project(c) for c in bank_covariances(tw,low)]))
    source = np.concatenate(source,axis=1)
    ranked = mutual_info_classif(source,sy,random_state=seed)
    keep = np.argsort(-ranked,kind="stable")[:24]
    return source[:,keep], np.concatenate(target,axis=1)[:,keep]


def lda(s, y, t, ty, q):
    groups = [(s,y)] if not len(t) else [(s,y),(t,ty)]
    means, covs = [], []
    for cls in np.unique(y):
        samples = [x[labels==cls] for x,labels in groups]
        mu = np.mean([x.mean(0) for x in samples],axis=0)
        means.append(mu)
        for x in samples:
            delta = x.mean(0)-mu
            covs.append(ledoit_wolf(x)[0]+np.outer(delta,delta))
    precision = np.linalg.pinv(np.mean(covs,axis=0))
    if len(means)==2:
        return (q - np.mean(means,axis=0)) @ (precision @ (means[1]-means[0]))
    means = np.stack(means)
    weights = means @ precision
    return q @ weights.T - 0.5*np.sum(weights*means,axis=1)


def lr(s, y, t, ty, q):
    x = np.concatenate([s,t])
    weights = np.ones(len(x))
    if len(t):
        weights[:len(s)] = len(s)/(2*len(s))
        weights[len(s):] = len(s)/(2*len(t))
    model = LogisticRegression(C=1,max_iter=2000).fit(x,np.r_[y,ty],sample_weight=weights)
    return model.decision_function(q)


def whiten(covs, reference):
    d,v = eigh(reference)
    w = (v / np.sqrt(np.maximum(d,1e-12))) @ v.T
    return w @ covs @ w.T


def sensorimotor_covariances(wide):
    # Match EEGMMIDB make_model: 8-30 Hz over the full four-second epoch.
    sos = butter(4, [8,30], fs=160, btype="bandpass", output="sos")
    covariance = Covariances(estimator="oas")
    blocks = []
    for i in range(0,len(wide),32):
        band = sosfiltfilt(sos,wide[i:i+32].astype(np.float64),axis=-1,padtype="odd",padlen=80)
        blocks.append(covariance.transform(band))
    return np.concatenate(blocks)


class Classical:
    def __init__(self,s,sy,sw,t,tw,domains,seed):
        self.y, self.domains = sy, domains
        self.fs,self.ft = fbcsp_features(sw,sy,tw,seed)
        self.sc = sensorimotor_covariances(s)
        self.tc = sensorimotor_covariances(t)
        ts = TangentSpace(metric="riemann").fit(self.sc)
        self.ss,self.st = ts.transform(self.sc),ts.transform(self.tc)
        aligned = np.empty_like(self.sc)
        for domain in np.unique(domains):
            ids = domains==domain
            aligned[ids] = whiten(self.sc[ids],self.sc[ids].mean(0))
        self.eats = TangentSpace(metric="riemann").fit(aligned)
        self.ea_source = self.eats.transform(aligned)

    def evaluate(self, support, labels, query):
        y = self.y
        a, b = self.fs,self.ft
        scores = {"fbcsp_source":lda(a,y,b[:0],labels[:0],b[query]),
                  "fbcsp_lda":lda(a,y,b[support],labels,b[query]),
                  "ts_source":lr(self.ss,y,self.st[:0],labels[:0],self.st[query]),
                  "ts_lr":lr(self.ss,y,self.st[support],labels,self.st[query])}
        target = self.tc[support]
        aligned = self.eats.transform(whiten(self.tc,target.mean(0)))
        scores["ea_ts_lr"] = lr(self.ea_source,y,aligned[support],labels,aligned[query])
        matrices = np.concatenate([self.sc,target])
        domains = np.r_[self.domains,np.repeat("target",len(target))]
        _, coded = encode_domains(matrices,np.r_[y,labels],domains)
        test = self.tc[query]
        for stage in (TLCenter("target"),TLScale("target",centered_data=True),TLRotate("target",metric="euclid")):
            matrices = stage.fit_transform(matrices,coded)
            test = stage.transform(test)
        ts = TangentSpace(metric="riemann").fit(matrices[:len(y)])
        features = ts.transform(matrices)
        scores["rpa_ts_lr"] = lr(features[:len(y)],y,features[len(y):],labels,ts.transform(test))
        return scores
