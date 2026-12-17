"""Use the B-H finite Dragonfly acquisition, caching full-pool kernel distances."""
from common import *
from scipy.linalg import solve_triangular
from scipy.spatial.distance import cdist
from sklearn.preprocessing import MinMaxScaler
sys.path.insert(0,str(BASE/'baselines/dragonfly'))
from dragonfly_finite import FiniteCandidateGPBandit,gpb_acquisitions
from dragonfly.gp.gp_core import _get_cholesky_decomp

class FullBandit(FiniteCandidateGPBandit):
    def _acquisition_values(self,positions,acquisition):
        g=self.gp
        anc=self._get_ancillary_data_for_acquisition(acquisition)
        halluc=anc.eval_points_in_progress if anc.handle_parallel=='halluc' else []
        pts=list(g.X)+list(halluc)
        lookup={self.features[i].tobytes():i for i in self.observed.union(self.pending)}
        ix=[lookup[np.asarray(x,dtype=float).tobytes()] for x in pts]
        ker=g.kernel; hp=ker.hyperparams
        scales=np.split(np.asarray(hp['dim_bandwidths']).ravel(),np.cumsum([b.shape[1] for b in self.blocks])[:-1])
        tables=[cdist(b/s,b/s,'sqeuclidean') for b,s in zip(self.blocks,scales)]
        chol=g.L
        if len(halluc):
            kh=ker(halluc,halluc);cross=ker(g.X,halluc)
            gram=np.block([[g.K_trtr_wo_noise,cross],[cross.T,kh]])
            chol=_get_cholesky_decomp(gram,g.noise_var,g.handle_non_psd_kernels)
        means=[];stds=[]
        for start in range(0,len(positions),4096):
            rows=positions[start:start+4096]
            sq=sum(tab[self.codes[rows,j,None],self.codes[ix,j][None,:]] for j,tab in enumerate(tables))
            if hasattr(ker,'norm_constant'):
                cross=hp['scale']*ker.norm_constant*ker._eval_kernel_values_unnormalised(np.sqrt(sq))
            else:
                assert type(ker).__name__=='SEKernel'
                cross=hp['scale']*np.exp(-sq/2)
            means.append(g.mean_func(self.features[rows[:1]])[0]+cross[:,:len(g.X)]@g.alpha)
            solved=solve_triangular(chol,cross.T,lower=True,check_finite=False)
            stds.append(np.sqrt(np.maximum(hp['scale']-np.einsum('ij,ij->j',solved,solved),0)))
        mean=np.concatenate(means);std=np.concatenate(stds)
        native=gpb_acquisitions._get_gp_eval_for_parallel_strategy(g,anc,'std')(self.features[positions[:7]])
        np.testing.assert_allclose(mean[:7],native[0],atol=1e-6,rtol=1e-5)
        np.testing.assert_allclose(std[:7],native[1],atol=2e-6,rtol=2e-5)
        if acquisition=='ucb':
            beta=gpb_acquisitions._get_ucb_beta_th(gpb_acquisitions._get_gp_ucb_dim(g),anc.t)
            return mean+beta*std
        scores=self._ei(mean,std,anc.curr_max_val)
        if acquisition=='ttei' and np.random.random()>=.5:
            k=self._argmax(scores)
            return self._ei(mean,np.sqrt(std**2+std[k]**2),mean[k])
        return scores

def make_dragon(t,seed):
    blocks=[np.clip(MinMaxScaler().fit_transform(b),0,1) for b in t.blocks]
    x=np.column_stack([b[t.codes[:,j]] for j,b in enumerate(blocks)])
    opt=FullBandit(x,range(t.n));opt.codes=t.codes;opt.blocks=blocks
    def propose(ids):
        opt.tell_indices([(i,float(t.score[i])) for i in ids[-t.batch_size:]])
        return [opt.ask_index() for _ in range(t.batch_size)]
    return propose
