"""Opt-in sample-space EN solver, copied from the validated step-one implementation.

For centered X,y and n fitting rows, minimize in the residual variable v:
 F(v)=||v||^2/2-y'v+||soft(X'v,n*l1)||^2/(2*n*l2).
Recover w=soft(X'v,n*l1)/(n*l2), with l2>0. The generalized
Hessian is I+X_active X_active'/(n*l2). Intercepts use fitting means.
"""
import numpy as np


def soft(values,threshold):
    return np.sign(values)*np.maximum(np.abs(values)-threshold,0.)


def certificate(x,y,coef,intercept,v,alpha,l1_ratio):
    n=len(y);l1=alpha*l1_ratio;l2=alpha*(1-l1_ratio)
    xc=x-x.mean(0);yc=y-y.mean();v=np.asarray(v)-np.mean(v)
    residual=y-(x@coef+intercept)
    conjugate_coef=soft(xc.T@v,n*l1)/(n*l2)
    primal=float(residual@residual/(2*n)+l1*np.abs(coef).sum()+.5*l2*(coef@coef))
    dual=float((yc@v-.5*(v@v))/n-.5*l2*(conjugate_coef@conjugate_coef))
    gradient=-xc.T@residual/n+l2*coef
    active=coef!=0
    violation=np.maximum(np.abs(gradient)-l1,0.)
    violation[active]=np.abs(gradient[active]+l1*np.sign(coef[active]))
    signed_gap=primal-dual
    roundoff=1000*np.finfo(float).eps*max(1.,abs(primal),abs(dual))
    assert signed_gap>=-roundoff, 'Primal/dual inequality violated'
    return {'primal_objective':primal,'dual_objective':dual,'signed_primal_dual_gap':signed_gap,
        'primal_dual_gap':max(0.,signed_gap),'gap_roundoff_bound':roundoff,
        'kkt_max_abs':float(violation.max()),'intercept_kkt_abs':float(abs(residual.mean())),
        'dual_mean_abs':float(abs(v.mean())),
        'primal_dual_stationarity_max':float(np.max(np.abs(residual-v)))}


class DualElasticNet:
    """Unweighted dense, unconstrained, single-target EN with 0<=ratio<1."""
    def __init__(self,alpha,l1_ratio,tol=1e-10,gradient_tol=1e-9,max_iter=500):
        self.alpha=float(alpha);self.l1_ratio=float(l1_ratio)
        self.tol=tol;self.gradient_tol=gradient_tol;self.max_iter=max_iter

    def fit(self,x,y):
        x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
        if x.ndim!=2 or y.ndim!=1 or x.shape[0]!=len(y) or not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError('Finite dense X and a one-dimensional y are required')
        if not self.alpha>0 or not 0<=self.l1_ratio<1:
            raise ValueError('This experimental dual solver requires alpha>0 and 0<=l1_ratio<1')
        n,p=x.shape
        mean_x=x.mean(0);mean_y=y.mean();xc=x-mean_x;yc=y-mean_y
        l1=self.alpha*self.l1_ratio;l2=self.alpha*(1-self.l1_ratio)
        v=np.zeros(n);history=[];converged=False
        def evaluate(value):
            s=xc.T@value
            shrunk=soft(s,n*l1)
            w=shrunk/(n*l2)
            f=float(.5*(value@value)-yc@value+(shrunk@shrunk)/(2*n*l2))
            return f,w,value-yc+xc@w,np.abs(s)>n*l1
        for iteration in range(self.max_iter+1):
            f,w,g,active=evaluate(v)
            history.append({'iteration':iteration,'dual_function':f,'gradient_max_abs':float(np.abs(g).max()),
                            'active_features':int(active.sum())})
            if np.abs(g).max()<=self.gradient_tol:
                converged=True;break
            if iteration==self.max_iter:break
            xa=xc[:,active]
            hessian=np.eye(n)+(xa@xa.T)/(n*l2)
            step=-np.linalg.solve(hessian,g)
            step-=step.mean()
            slope=float(g@step)
            assert slope<0, 'Newton direction must decrease the dual objective'
            scale=1.
            for backtrack in range(60):
                candidate=v+scale*step;candidate-=candidate.mean()
                fnew=evaluate(candidate)[0]
                if fnew<=f+1e-4*scale*slope+1e-14*max(1.,abs(f)):
                    v=candidate;break
                scale*=.5
            else:
                raise RuntimeError('Dual line search did not find a decreasing step')
            history[-1]['step_scale']=scale
        self.coef_=w;self.intercept_=float(mean_y-mean_x@w)
        self.dual_variable_=v;self.n_iter_=iteration;self.n_features_in_=p
        self.history_=history
        self.certificate_=certificate(x,y,w,self.intercept_,v,self.alpha,self.l1_ratio)
        self.dual_gap_=self.certificate_['primal_dual_gap']
        self.converged_=bool(converged and self.dual_gap_<=self.tol*max(float(np.var(y)),1.)
            and self.certificate_['kkt_max_abs']<=1e-8 and self.certificate_['intercept_kkt_abs']<=1e-8)
        return self

    def predict(self,x):
        return np.asarray(x)@self.coef_+self.intercept_
