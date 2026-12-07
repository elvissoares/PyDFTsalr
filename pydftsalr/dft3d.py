import numpy as np
from numpy import pi, log, meshgrid
import timeit
from .aux import sigmaLancsozFT, w3FT, w2FT, YKFT
import torch
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2023-10-01
# Updated: 2025-02-18

" The DFT model for SALR fluid on 3d geometries"

class dft3d():
    def __init__(self,gridsize):
        self.Ncell = gridsize 
        self.Ncelltot = self.Ncell[0]*self.Ncell[1]*self.Ncell[2]
        self.D = 1.0
        self.rho = torch.zeros((self.Ncell[0],self.Ncell[1],self.Ncell[2]),dtype=torch.float32, device=device)

    def Set_FluidProperties(self,K,Z,sigma=1.0):
        self.sigma = sigma
        self.Kyk = K
        self.Zyk = Z

    def Set_Diffusion(self,D=1.0):
        self.D = D
    
    # Lgrid: box lengths of an orthorhombic cell.
    # cell (optional): 3x3 matrix whose ROWS are the cell vectors a_1, a_2, a_3 (triclinic cell).
    #   The grid index i_j runs along a_j: r = sum_j (i_j/N_j) a_j, and k = 2 pi H^{-1} m
    #   (m = integer Miller indices). Lgrid is then ignored and set to |a_j|.
    #   cell = diag(Lgrid) reproduces the orthorhombic case exactly.
    def Set_Geometry(self,Lgrid,cell=None):
        if cell is None:
            cell = np.diag(np.asarray(Lgrid,dtype=float))
        self.H = np.asarray(cell,dtype=float)
        self.Lgrid = np.linalg.norm(self.H,axis=1)
        self.orthorhombic = np.allclose(self.H,np.diag(np.diag(self.H)))

        self.delta = self.Lgrid/self.Ncell
        self.Ngrid = np.array([self.Ncell[0],self.Ncell[1],self.Ncell[2]])
        self.Ngridtot = self.Ngrid[0]*self.Ngrid[1]*self.Ngrid[2]

        # Cartesian coordinates of the grid points
        s = [np.arange(n)/n for n in self.Ngrid]
        S1,S2,S3 = meshgrid(s[0],s[1],s[2],indexing ='ij')
        self.X = S1*self.H[0,0] + S2*self.H[1,0] + S3*self.H[2,0]
        self.Y = S1*self.H[0,1] + S2*self.H[1,1] + S3*self.H[2,1]
        self.Z = S1*self.H[0,2] + S2*self.H[1,2] + S3*self.H[2,2]
        self.x, self.y, self.z = self.X[:,0,0], self.Y[0,:,0], self.Z[0,0,:]
        del S1,S2,S3
        self.Vol = abs(np.linalg.det(self.H))
        self.dV = self.Vol/self.Ngridtot

        # Miller indices and wavevectors k = 2 pi H^{-1} m
        m = [np.fft.fftfreq(n)*n for n in self.Ngrid]
        M1,M2,M3 = meshgrid(m[0],m[1],m[2],indexing ='ij')
        Hinv = np.linalg.inv(self.H)
        Kx = 2*pi*(Hinv[0,0]*M1 + Hinv[0,1]*M2 + Hinv[0,2]*M3)
        Ky = 2*pi*(Hinv[1,0]*M1 + Hinv[1,1]*M2 + Hinv[1,2]*M3)
        Kz = 2*pi*(Hinv[2,0]*M1 + Hinv[2,1]*M2 + Hinv[2,2]*M3)
        # fractional frequencies m_j/max(m_j): used by the Lanczos filter and the DDFT dealiasing
        # (strain invariant; equal to k_j/kcut_j for an orthorhombic cell)
        self.Mfrac = [M1/m[0].max(), M2/m[1].max(), M3/m[2].max()]
        self.kcut = torch.tensor([2*pi*m[j].max()/self.Lgrid[j] for j in range(3)])

        self.Kx,self.Ky,self.Kz = torch.tensor(Kx),torch.tensor(Ky),torch.tensor(Kz)
        self.K = torch.stack((self.Kx,self.Ky,self.Kz)).to(torch.float32).to(device)
        self.Knorm = np.sqrt(Kx**2 + Ky**2 + Kz**2)
        del M1,M2,M3,Kx,Ky,Kz

        # creating arrays
        self.rho_hat = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.complex64, device=device)

        self.Vext = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        
        self.c1 = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        self.c1_hat = torch.empty_like(self.rho_hat, device=device)
        self.c1hs = torch.zeros_like(self.c1, device=device)
        self.c1att = torch.zeros_like(self.c1, device=device)

        self.n0 = torch.empty_like(self.rho, device=device)
        self.n1 = torch.empty_like(self.rho, device=device)
        self.n3 = torch.empty_like(self.rho, device=device)
        self.n2 = torch.empty_like(self.rho, device=device)
        self.n2vec = torch.empty((3,self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        self.n1vec = torch.empty_like(self.n2vec, dtype=torch.float32, device=device)

        # Defining the weight functions
        self.sigmaLancsoz = torch.tensor(sigmaLancsozFT(self.Mfrac[0],self.Mfrac[1],self.Mfrac[2],(1.0,1.0,1.0)),dtype=torch.complex64, device=device)
        self.w3_hat = torch.tensor(w3FT(self.Knorm,sigma=self.sigma),dtype=torch.complex64, device=device)*self.sigmaLancsoz
        self.w2_hat = torch.tensor(w2FT(self.Knorm,sigma=self.sigma),dtype=torch.complex64, device=device)*self.sigmaLancsoz
        self.w2vec_hat = self.K*(-1.0j*self.w3_hat)

        self.uint = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        self.utyk_hat = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.complex64, device=device) 
        for i in range(len(self.Kyk)):
            self.utyk_hat[:] += torch.tensor(self.Kyk[i]*YKFT(self.Knorm,self.Zyk[i],self.sigma),dtype=torch.complex64, device=device)*self.sigmaLancsoz # to avoid Gibbs phenomenum
            self.utyk_hat[:] += torch.tensor(self.Kyk[i]*w3FT(self.Knorm,sigma=2*self.sigma),dtype=torch.complex64, device=device)*self.sigmaLancsoz # to avoid Gibbs phenomenum
        self.amft = self.utyk_hat[0,0,0].real

        del self.sigmaLancsoz      

    def Set_Temperature(self,kT):
        self.kT = kT
        self.beta = 1/self.kT

    def Set_BulkDensity(self,rhob):
        self.rhob = rhob             
        self.Calculate_mu()
        
    def Set_External_Potential(self,Vext):

        self.Vext[:] = torch.tensor(Vext,dtype=torch.float32, device=device)
        self.mask = (self.Vext<16128)
        self.Vext[self.Vext>=16128] = 16128

    def Set_InitialCondition(self):

        self.rho[:] = 0.0
        self.rho[self.mask] = self.rhob
        # self.rho[self.mask] = self.rhob*torch.exp(-0.01*self.beta*self.Vext[self.mask])

        self.Update_System()

    def GetSystemInformation(self):
        print('============== The DFT 3D for Multiple Yukawa fluids ==============')
        print('The grid is',self.Ngrid)
        print('--- Geometry properties ---')
        print('Lx =', self.Lgrid[0], ' A')
        print('Ly =', self.Lgrid[1], ' A')
        print('Lz =', self.Lgrid[2], ' A')
        print('delta = ', self.delta, ' A')
        print('Vol =',self.Vol, ' A³')
    
    def GetFluidInformation(self):
        print('--- Fluid properties ---')
        print('K/kB =', self.Kyk, ' K')
        print('Z/sigma =', self.Zyk)
        print('sigma =', self.sigma, ' A')

    def GetFluidTemperatureInformation(self):
        print('Temperature =', self.kT, ' K')

    def GetFluidDensityInformation(self):
        print('Bulk Density:',self.rhob, ' particles/A³')
        print('muid:',self.muid.round(3))
        print('muhs:',self.muhs.round(3))
        print('muatt:',self.muatt.round(3))

    def Update_System(self):
        self.Calculate_FT()
        self.Calculate_weighted_densities()
        self.Calculate_c1()
        self.Calculate_Omega()

    def Calculate_FT(self):
        self.rho_hat[:] = torch.fft.fftn(self.rho)

    def Calculate_weighted_densities(self):

        # Unpack the results and assign to self.n 
        self.n3[:] = torch.fft.ifftn(self.rho_hat*self.w3_hat).real
        self.n2[:] = torch.fft.ifftn(self.rho_hat*self.w2_hat).real
        self.n2vec[:] = torch.fft.ifftn(self.rho_hat*self.w2vec_hat,dim=(1,2,3)).real

        self.n3[self.n3>=1.0] = 1.0-1e-30 # to avoid Nan on some calculations
        self.xi = (self.n2vec*self.n2vec).sum(dim=0)/((self.n2+1e-30)**2)
        self.xi[self.xi>=1.0] = 1.0-1e-30

        self.n1vec[:] = self.n2vec/(2*pi*self.sigma)

        self.n0[:] = self.n2/(pi*self.sigma**2)
        self.n1[:] = self.n2/(2*pi*self.sigma)
        
        self.phi1 = -torch.log(1-self.n3)
        self.dphi1dn3 = 1.0/(1.0-self.n3)
        self.phi2 = 1.0/(1.0-self.n3)
        self.dphi2dn3 = 1.0/(1.0-self.n3)**2
        self.phi3 = torch.where(self.n3 <=1e-3, (1.5+8*self.n3/3+15*self.n3**2/4)/(36*pi), (self.n3+(1-self.n3)**2*torch.log(1-self.n3))/(36*pi*self.n3**2*(1-self.n3)**2))
        self.dphi3dn3 = torch.where(self.n3 <=1e-3, (8/3+7.5*self.n3+72*self.n3**2/5)/(36*pi), -(self.n3*(2-5*self.n3+self.n3**2)+2*(1-self.n3)**3*torch.log(1-self.n3))/(36*pi*self.n3**3*(1-self.n3)**3))
        
        self.uint[:] = torch.fft.ifftn(self.rho_hat*self.utyk_hat).real

    def Calculate_Free_energy(self):

        self.fid = self.kT*self.rho*(torch.log(self.rho+1.0e-16)-1.0)
        self.Fid = torch.sum(self.fid)*self.dV

        self.fhs = self.kT*(self.n0*self.phi1+self.phi2*(self.n1*self.n2-(self.n1vec*self.n2vec).sum(dim=0)) + self.phi3*self.n2**3*(1-self.xi)**3)
        self.Fhs = torch.sum(self.fhs)*self.dV

        self.ftyk = 0.5*self.rho*self.uint
        self.Ftyk = torch.sum(self.ftyk)*self.dV

        self.f = self.fid + self.fhs + self.ftyk

        self.Fexc =  self.Fhs + self.Ftyk
        self.F = self.Fid + self.Fexc

    def Calculate_Omega(self):
        self.Calculate_Free_energy()
        self.Omega = self.F + torch.sum((self.Vext-self.mu)*self.rho)*self.dV

    def Calculate_c1(self):

        self.c1_hat[:] = -torch.fft.fftn(self.phi1)/(pi*self.sigma**2)*self.w2_hat #dPhidn0
        self.c1_hat[:] += -torch.fft.fftn((self.n2*self.phi2) )/(2*pi*self.sigma)*self.w2_hat #dPhidn1
        self.c1_hat[:] += -torch.fft.fftn((self.n1*self.phi2 + 3*(self.n2**2)*(1+self.xi)*((1-self.xi)**2)*self.phi3))*self.w2_hat #dPhidn2
        self.c1_hat[:] += -torch.fft.fftn((self.n0*self.dphi1dn3 +(self.n1*self.n2-(self.n1vec*self.n2vec).sum(dim=0))*self.dphi2dn3 + (self.n2**3*(1-self.xi)**3)*self.dphi3dn3) )*self.w3_hat #dPhidn3
        self.c1_hat[:] += (torch.fft.fftn( (-self.n2vec*self.phi2), dim=(1,2,3))/(2*pi*self.sigma)*self.w2vec_hat).sum(dim=0) #dPhidn1vec
        self.c1_hat[:] += (torch.fft.fftn( (-self.n1vec*self.phi2 + (- 6*self.n2*self.n2vec*(1-self.xi)**2)*self.phi3), dim=(1,2,3))*self.w2vec_hat).sum(dim=0)#dPhidn2vec

        self.c1hs[:] = torch.fft.ifftn(self.c1_hat).real

        self.c1att[:] = -self.beta*self.uint

        self.c1_hat[:] += torch.fft.fftn(self.c1att)

        self.c1[:] = self.c1hs + self.c1att

    def Calculate_mu(self):
        self.muid = self.kT*log(self.rhob)

        n3 = self.rhob*pi*self.sigma**3/6
        n2 = self.rhob*pi*self.sigma**2
        n1 = self.rhob*self.sigma/2
        n0 = self.rhob

        phi1 = -log(1-n3)
        dphi1dn3 = 1.0/(1.0-n3)
        phi2 = 1.0/(1.0-n3)
        dphi2dn3 = 1.0/(1.0-n3)**2
        phi3 = (n3+(1-n3)**2*log(1-n3))/(36*pi*n3**2*(1-n3)**2)
        dphi3dn3 = -(n3*(2-5*n3+n3**2)+2*(1-n3)**3*log(1-n3))/(36*pi*n3**3*(1-n3)**3)

        dPhidn0 = phi1
        dPhidn1 = n2*phi2
        dPhidn2 = n1*phi2 + (3*n2**2)*phi3
        dPhidn3 = n0*dphi1dn3 +(n1*n2)*dphi2dn3 + (n2**3)*dphi3dn3
        self.muhs = self.kT*(dPhidn0+dPhidn1*self.sigma/2+dPhidn2*pi*self.sigma**2+dPhidn3*pi*self.sigma**3/6)

        self.muatt = self.rhob*self.amft

        self.muexc = self.muhs + self.muatt
        self.mu = self.muid + self.muexc

    # Anderson acceleration of the fixed point  ln rho = c1[rho] + beta*mu - beta*Vext
    # H. F. Walker and P. Ni, SIAM J. Numer. Anal. 49, 1715 (2011), https://doi.org/10.1137/10078356X
    # The iterate ln(rho) and the least-squares problem are kept in float64: in float32 the small
    # steps near convergence are lost below the resolution of ln(rho).
    # Without a good initial profile it may converge to the homogeneous fluid (it looks for a zero of
    # the residual, not for a minimum of Omega); use it from a converged/nearby profile or after an
    # ABC-FIRE warm-up (warm_start=False in Calculate_Equilibrium).
    def _Anderson(self,atol,rtol,max_iter,m=5,mix=0.02,Nbulk=None,max_step=0.3,Nstall=200,logoutput=False):

        dV = float(self.dV)

        def evaluate(x):
            if Nbulk is not None: # canonical: impose N and use the rho-weighted Lagrange multiplier
                x = x + (np.log(Nbulk) - torch.log(torch.exp(x).sum()*dV))
            self.rho[:] = torch.exp(x).to(self.rho.dtype)
            self.Update_System()
            if Nbulk is not None:
                N = self.rho.sum()*self.dV
                self.mu = torch.sum(self.kT*(x.to(self.rho.dtype)-self.c1)*self.rho)*self.dV/N
                self.Calculate_Omega() # Omega = F - mu*N with the updated Lagrange multiplier
            f = (self.c1 + self.beta*self.mu - self.beta*self.Vext).double() - x
            sk = atol+rtol*torch.abs(self.rho)
            err = (torch.norm(self.rho*f/sk)/np.sqrt(self.Ngridtot)).item()
            return x, f, err

        x, f, err = evaluate(torch.log(self.rho+1.0e-30).double())
        dX, dF = [], []
        best_err, best_x, best_fnorm = err, x.clone(), torch.norm(f).item()
        stall = 0
        it = 0
        if logoutput: print('Anderson:',it,self.Omega.item(),err)

        while err >= 1.0 and it < max_iter:
            step = mix*f
            k = len(dF)
            if k > 0:
                A = torch.empty((k,k),dtype=torch.float64,device=x.device)
                b = torch.empty(k,dtype=torch.float64,device=x.device)
                for i in range(k):
                    b[i] = torch.sum(dF[i]*f)
                    for j in range(i,k):
                        A[i,j] = torch.sum(dF[i]*dF[j])
                        A[j,i] = A[i,j]
                A += 1e-10*torch.trace(A)*torch.eye(k,dtype=torch.float64,device=x.device)
                gamma = torch.linalg.solve(A,b)
                for i in range(k):
                    step -= gamma[i]*(dX[i]+mix*dF[i])
            smax = step.abs().max().item()
            if smax > max_step: step *= max_step/smax

            x_new, f_new, err_new = evaluate(x+step)
            it += 1
            if not np.isfinite(err_new):
                print('DFT::Anderson: NaN found; returning the best profile (error = %g).' % best_err)
                break
            dX.append(x_new-x); dF.append(f_new-f)
            if len(dX) > m:
                dX.pop(0); dF.pop(0)
            x, f, err = x_new, f_new, err_new

            fnorm = torch.norm(f).item()
            if fnorm > 10*best_fnorm: # residual grew: restart the history
                dX.clear(); dF.clear()
            best_fnorm = min(best_fnorm,fnorm)
            if err < best_err*(1-1e-3):
                best_err, stall = err, 0
                best_x.copy_(x)
            else:
                stall += 1
                if stall > Nstall:
                    print('DFT::Anderson: no progress in %d iterations; returning the best profile (error = %g).' % (Nstall,best_err))
                    break
            if logoutput: print('Anderson:',it,self.Omega.item(),err)

        if not (err < 1.0) and not (err <= best_err):
            x, f, err = evaluate(best_x)
        del dX, dF
        return it, err

    def _Equilibrium_Anderson(self,canonical,alpha0,dt,atol,rtol,max_iter,m,mix,warm_start,Nstall,logoutput):
        starttime = timeit.default_timer()
        n0 = 0
        if not warm_start: # ABC-FIRE until the error is 100 times the target, then Anderson
            if canonical:
                self.Calculate_Canonical_Equilibrium(alpha0=alpha0,dt=dt,atol=100*atol,rtol=100*rtol,max_iter=max_iter,method='abc-fire',Nstall=Nstall)
            else:
                self.Calculate_Equilibrium(alpha0=alpha0,dt=dt,atol=100*atol,rtol=100*rtol,max_iter=max_iter,method='abc-fire',Nstall=Nstall)
            n0 = self.Niter
        Nbulk = self.rhob*self.Vol if canonical else None
        niter, error = self._Anderson(atol,rtol,max_iter,m=m,mix=mix,Nbulk=Nbulk,logoutput=logoutput)
        self.Niter = n0 + niter
        self.Nabs = self.rho.sum()*self.dV
        torch.cuda.empty_cache()
        if logoutput:
            print("Time to achieve equilibrium:", timeit.default_timer() - starttime, 'sec')
            print('Number of iterations (ABC-FIRE + Anderson):', n0, '+', niter)
            print('error:', error)
            print('---- Equilibrium quantities ----')
            print('Omega/Vol =',self.Omega.cpu().numpy()/self.Vol)
            print('mu =',self.mu)
            print('Nabs =',self.Nabs.cpu().numpy())
            print('rhomean =',self.rho.mean().cpu().numpy())
            print('================================')

    # Calculate Equilibrium using the optmization algorithms
    # method: 'abc-fire' (default), 'picard' or 'anderson'
    #   anderson: m = history size, mix = Picard mixing (stable for mix <~ 2/max(1-rho*c2), ~0.02 here),
    #             warm_start=True skips the ABC-FIRE warm-up (use it when rho is already close to the solution)
    # Nstall: ABC-FIRE stops (and returns the best profile) when the error does not decrease for Nstall
    #         iterations, e.g. when the tolerance is below the float32 noise floor (rms(rho*F) ~ 1e-7).
    def Calculate_Equilibrium(self,alpha0=0.25,dt=0.1,atol=1e-6,rtol=1e-5,max_iter=9999,method='abc-fire',logoutput=False,m=5,mix=0.02,warm_start=False,Nstall=1000):

        if method == 'anderson':
            return self._Equilibrium_Anderson(False,alpha0,dt,atol,rtol,max_iter,m,mix,warm_start,Nstall,logoutput)

        starttime = timeit.default_timer()

        alpha = alpha0

        lnrho = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        lnrho[:] = torch.log(self.rho+1.0e-30) # to avoid log(0)
        self.Update_System()

        F = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        sk = torch.empty_like(F)
        F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
        sk[:] = atol+rtol*torch.abs(self.rho)
        error = torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)

        if logoutput: 
            print('Iter.','Omega','error','|','alpha','dt')
            print(0,self.Omega.cpu().numpy(),error.cpu().numpy(),'|',alpha,dt)

        if method == 'picard':
            # Picard algorithm
            
            for i in range(max_iter):                
                lnrho[:] += alpha*F
                self.rho[:] = torch.exp(lnrho)
                self.Update_System()
                F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
                
                self.Niter = i+1
                sk[:]=atol+rtol*torch.abs(self.rho)
                error = torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)
                if logoutput: print(self.Niter,self.Omega.cpu().numpy(),error.cpu().numpy())
                if error < 1.0: break

        elif method == 'abc-fire':
            # ABC-Fire algorithm https://doi.org/10.1016/j.commatsci.2022.111978
            Ndelay = 20
            Nnegmax = 2000
            dtmax = 10*dt
            dtmin = 0.02*dt
            Npos = 1
            Nneg = 0
            finc = 1.1
            fdec = 0.5
            fa = 0.99
            V = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
            i = 0 
            self.Niter = 0

            # best profile found so far (returned if the iteration stalls or produces NaN)
            best_error = error.item()
            best_lnrho = lnrho.clone()
            stall = 0
            def restore_best():
                lnrho[:] = best_lnrho
                self.rho[:] = torch.exp(lnrho)
                self.Update_System()
                F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
                sk[:] = atol+rtol*torch.abs(self.rho)
                return torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)

            while i < max_iter:

                P = torch.sum(F*V) # dissipated power
                if (P>0):
                    Npos = Npos + 1
                    if Npos>Ndelay:
                        dt = min(dt*finc,dtmax)
                        alpha = max(1.0e-10,alpha*fa)
                else:
                    Npos = 1
                    Nneg = Nneg + 1
                    if Nneg > Nnegmax: break
                    if i> Ndelay:
                        dt = max(dt*fdec,dtmin)
                        alpha = alpha0
                    lnrho[:] -= V*0.5*dt
                    V[:] = 0.0
                    self.rho[:] = torch.exp(lnrho)
                    self.Update_System()

                V[:] += F*0.5*dt
                V[:] = (1/(1-(1-alpha)**Npos))*((1-alpha)*V + alpha*F*torch.norm(V)/torch.norm(F))
                lnrho[:] += dt*V
                self.rho[:] = torch.exp(lnrho)
                self.Update_System()
                F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
                V[:] += F*0.5*dt

                self.Niter = i+1
                i += 1
                sk[:]=atol+rtol*torch.abs(self.rho)
                error = torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)

                if logoutput: print(self.Niter,self.Omega.cpu().numpy(),error.cpu().numpy(),'|',alpha,dt)
                if error < 1.0 and self.Niter> Ndelay: break
                if not torch.isfinite(error):
                    print('DFT::ABC-FIRE: NaN found; returning the best profile (error = %g).' % best_error)
                    error = restore_best()
                    break
                if error.item() < best_error*(1-1e-3):
                    best_error, stall = error.item(), 0
                    best_lnrho[:] = lnrho
                else:
                    stall += 1
                    if stall > Nstall:
                        print('DFT::ABC-FIRE: no progress in %d iterations; returning the best profile (error = %g). The tolerance may be below the float32 noise floor.' % (Nstall,best_error))
                        error = restore_best()
                        break
                
            del V, best_lnrho

        del F  
        torch.cuda.empty_cache()

        self.Nabs = self.rho.sum()*self.dV
        
        if logoutput:
            print("Time to achieve equilibrium:", timeit.default_timer() - starttime, 'sec')
            print('Number of iterations:', self.Niter)
            print('error:', error.cpu().numpy())
            print('---- Equilibrium quantities ----')
            print('Fid/Vol =',self.Fid.cpu().numpy()/self.Vol)
            print('Fexc/Vol =',self.Fexc.cpu().numpy()/self.Vol)
            print('beta*F/Vol =',self.beta*(self.F/self.Vol).cpu().numpy())
            print('Omega/Vol =',self.Omega.cpu().numpy()/self.Vol)
            print('mu =',self.mu)
            print('Nbulk =',self.rhob*self.Vol)
            print('Nabs =',self.Nabs.cpu().numpy())
            print('rhomean =',self.rho.mean().cpu().numpy())
            print('================================')

    # Calculate Equilibrium using the optmization algorithms (fixed number of particles N = rhob*Vol)
    # method: 'abc-fire' (default) or 'anderson' (same options as Calculate_Equilibrium)
    def Calculate_Canonical_Equilibrium(self,alpha0=0.25,dt=0.1,atol=1e-6,rtol=1e-5,max_iter=9999,method='abc-fire',logoutput=False,m=5,mix=0.02,warm_start=False,Nstall=1000):

        # The Lagrange multiplier is recomputed from rho before it is used, but Update_System
        # (via Calculate_Omega) reads self.mu first: give it a placeholder when only rhob was set.
        if not hasattr(self,'mu'):
            self.mu = 0.0

        if method == 'anderson':
            return self._Equilibrium_Anderson(True,alpha0,dt,atol,rtol,max_iter,m,mix,warm_start,Nstall,logoutput)

        starttime = timeit.default_timer()

        alpha = alpha0

        Nbulk = self.rhob*self.Vol

        lnrho = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        lnrho[:] = torch.log(self.rho+1.0e-30) # to avoid log(0)

        # The number of particles is imposed by renormalizing rho after every update.
        # The Lagrange multiplier mu is then the rho-weighted average of kT*(ln rho - c1),
        # which makes the update direction F orthogonal to dN (sum(rho*F) = 0).
        # (Dividing by Nbulk with N != Nbulk gives dN/dt ~ beta*mu*(N-Nbulk), which
        # diverges for mu > 0.)
        def conserve_N():
            lnrho[:] += np.log(Nbulk) - torch.log(torch.exp(lnrho).sum()*self.dV)
            self.rho[:] = torch.exp(lnrho)

        conserve_N()
        Nabs = self.rho.sum()*self.dV
        self.Update_System()
        self.mu = torch.sum(self.kT*(lnrho-self.c1)*self.rho)*self.dV/Nabs
        self.Calculate_Omega() # Omega = F - mu*N with the updated Lagrange multiplier

        F = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
        sk = torch.empty_like(F)
        F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
        sk[:] = atol+rtol*torch.abs(self.rho)
        error = torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)

        if logoutput: print(0,self.F.cpu().numpy(),Nabs.cpu().numpy()/self.Vol,self.mu.cpu().numpy(),'|',error.cpu().numpy(),dt)

        if method == 'abc-fire':
            # ABC-Fire algorithm https://doi.org/10.1016/j.commatsci.2022.111978
            Ndelay = 20
            Nnegmax = 2000
            dtmax = 10*dt
            dtmin = 0.02*dt
            Npos = 1
            Nneg = 0
            finc = 1.1
            fdec = 0.5
            fa = 0.99
            V = torch.zeros((self.Ngrid[0],self.Ngrid[1],self.Ngrid[2]),dtype=torch.float32, device=device)
            i = 0 
            self.Niter = 0

            # best profile found so far (returned if the iteration stalls or produces NaN)
            best_error = error.item()
            best_lnrho = lnrho.clone()
            stall = 0
            def restore_best():
                lnrho[:] = best_lnrho
                conserve_N()
                self.Update_System()
                N = self.rho.sum()*self.dV
                self.mu = torch.sum(self.kT*(lnrho-self.c1)*self.rho)*self.dV/N
                self.Calculate_Omega() # Omega = F - mu*N with the updated Lagrange multiplier
                F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
                sk[:] = atol+rtol*torch.abs(self.rho)
                return torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)

            while i < max_iter:

                Nabs = self.rho.sum()*self.dV

                P = torch.sum(F*V) # dissipated power
                if (P>0):
                    Npos = Npos + 1
                    if Npos>Ndelay:
                        dt = min(dt*finc,dtmax)
                        alpha = max(1.0e-10,alpha*fa)
                else:
                    Npos = 1
                    Nneg = Nneg + 1
                    if Nneg > Nnegmax: break
                    if i> Ndelay:
                        dt = max(dt*fdec,dtmin)
                        alpha = alpha0
                    lnrho[:] -= V*0.5*dt
                    V[:] = 0.0
                    conserve_N()
                    self.Update_System()

                V[:] += F*0.5*dt
                V[:] = (1/(1-(1-alpha)**Npos))*((1-alpha)*V + alpha*F*torch.norm(V)/torch.norm(F))
                lnrho[:] += dt*V
                conserve_N()
                self.Update_System()
                Nabs = self.rho.sum()*self.dV
                self.mu =  torch.sum(self.kT*(lnrho-self.c1)*self.rho)*self.dV/Nabs
                self.Calculate_Omega() # Omega = F - mu*N with the updated Lagrange multiplier
                F[:] = -(lnrho - self.c1 - self.beta*self.mu + self.beta*self.Vext)
                V[:] += F*0.5*dt

                self.Niter = i+1
                i += 1
                sk[:]=atol+rtol*torch.abs(self.rho)
                error = torch.norm(self.rho*F/sk)/np.sqrt(self.Ngridtot)
                
                if logoutput: print(self.Niter,self.F.cpu().numpy(),Nabs.cpu().numpy()/self.Vol,self.mu.cpu().numpy(),'|',error.cpu().numpy(),alpha,dt)
                if error < 1.0 and self.Niter> Ndelay: break
                if not torch.isfinite(error):
                    print('DFT::ABC-FIRE: NaN found; returning the best profile (error = %g).' % best_error)
                    error = restore_best()
                    break
                if error.item() < best_error*(1-1e-3):
                    best_error, stall = error.item(), 0
                    best_lnrho[:] = lnrho
                else:
                    stall += 1
                    if stall > Nstall:
                        print('DFT::ABC-FIRE: no progress in %d iterations; returning the best profile (error = %g). The tolerance may be below the float32 noise floor.' % (Nstall,best_error))
                        error = restore_best()
                        break
                
            del V, best_lnrho

        del F  
        torch.cuda.empty_cache()

        Nabs = self.rho.sum()*self.dV
        self.Nabs = Nabs

        if logoutput:
            print("Time to achieve equilibrium:", timeit.default_timer() - starttime, 'sec')
            print('Number of iterations:', self.Niter)
            print('error:', error.cpu().numpy())
            print('---- Equilibrium quantities ----')
            print('Fid =',self.Fid.cpu().numpy())
            print('Fexc =',self.Fexc.cpu().numpy())
            print('Omega =',self.Omega.cpu().numpy())
            # print('Nbulk =',self.Nbulk)
            print('Nabs =',Nabs.cpu().numpy())
            print('================================')

    def Set_Dynamics(self,dt=1e-4):
        self.h = dt*self.sigma**2/self.D # in scales of diffusion
        # The linear terms of PDE
        Loperator_k = torch.tensor(-self.D*self.Knorm**2,dtype=torch.float32,device=device)
        self.Tlinear_k = torch.exp(self.h*Loperator_k) 
        # Dealising matrix
        Mf = [torch.tensor(np.abs(mf)) for mf in self.Mfrac] # |m_j|/max(m_j) = |k_j|/kcut_j for orthorhombic cells
        dealias = ((Mf[0] < 2.0/3.0)*(Mf[1] < 2.0/3.0)*(Mf[2] < 2.0/3.0)).to(device)
        # Defining the time marching operators arrays
        self.Tnon_k = dealias*self.h*torch.where(self.Tlinear_k == 1.0,1.0,(self.Tlinear_k -1.0)/torch.log(self.Tlinear_k ))

        self.Noperator_k = torch.zeros_like(self.rho_hat,device=device)

        self.Calculate_FT()

    # Compute a new time step using the exponential integrators in pseudo spectral methods
    def Calculate_TimeStep(self,ti,tf):

        Nsteps = int((tf-ti)/self.h)
        
        self.Calculate_FT()

        for i in range(Nsteps):
            self.Calculate_weighted_densities()
            self.Calculate_c1()
            
            # calculate the nonlinear operator (with dealising)
            self.Noperator_k[:] = -1.0j*self.D*self.K[0]*torch.fft.fftn(self.rho*torch.fft.ifftn(1.0j*self.K[0]*self.c1_hat).real)
            self.Noperator_k[:] += -1.0j*self.D*self.K[1]*torch.fft.fftn(self.rho*torch.fft.ifftn(1.0j*self.K[1]*self.c1_hat).real)
            self.Noperator_k[:] += -1.0j*self.D*self.K[2]*torch.fft.fftn(self.rho*torch.fft.ifftn(1.0j*self.K[2]*self.c1_hat).real)

            # updating in time
            self.rho_hat[:] = self.rho_hat*self.Tlinear_k + self.Noperator_k*self.Tnon_k 

            # IFT to next step
            self.rho[:] = torch.fft.ifftn(self.rho_hat).real 
            self.rho[self.rho<1.0e-30] = 1.0e-30 # to avoid zeros

        # Update Free-energy and so on
        self.Update_System()


