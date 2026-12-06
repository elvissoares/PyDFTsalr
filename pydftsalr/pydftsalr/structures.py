import numpy as np
import torch
# Author: Elvis do A. Soares
# Github: @elvissoares
# Date: 2024-08-20

def gaussian(X,Y,Z,mu,L,sigma):
    return np.power(1/(2*np.pi*sigma**2),1.5)*torch.exp(-0.5*(X-mu[0]*L[0])**2/sigma**2)*torch.exp(-0.5*(Y-mu[1]*L[1])**2/sigma**2)*torch.exp(-0.5*(Z-mu[2]*L[2])**2/sigma**2)

def sphere(X,Y,Z,mu,L,diameter):
    return torch.where((X-mu[0]*L[0])**2 + (Y-mu[1]*L[1])**2 + (Z-mu[2]*L[2])**2 < 0.25*diameter**2, 1.0, 0.0)

def Ngridpattern(pattern):
    if pattern == 'lamelar':
        Ngridarray = (16,16,128)
    elif pattern == 'hex' or pattern == 'inverted-hex':
        Ngridarray = (8,128,128)
    elif pattern == 'ia3d' or pattern == 'inverted-ia3d' :
        Ngridarray = (192,192,192)
    elif pattern == 'sc' or pattern == 'inverted-sc' or pattern == 'bcc' or pattern == 'inverted-bcc' or pattern == 'fcc' or pattern == 'inverted-fcc' or pattern == 'a15' or pattern == 'inverted-a15':
        Ngridarray = (128,128,128)
    elif pattern == 'hcp' or pattern == 'inverted-hcp':
        Ngridarray = (128,96,128)
        # Ngridarray = (256,128,256)
    elif pattern == 'c14' or pattern == 'inverted-c14' :
        Ngridarray = (128,256,256)
    elif pattern == 'c15' or pattern == 'inverted-c15':
        Ngridarray = (192,192,192)
    elif pattern == 'sigma' or pattern == 'inverted-sigma':
        Ngridarray = (256,256,128)
    return Ngridarray

def pattern_cell(L,pattern):
    if pattern == 'lamelar':
        Lx = Ly = Lz = L
    elif pattern == 'hex' or pattern == 'inverted-hex':
        # rectangular cell of the 2D hexagonal lattice with nearest-neighbour distance L:
        # cylinders at (y,z) = (0,0) and (L/2, sqrt(3)L/2) -> Lz/Ly = sqrt(3)
        # (the previous Ly = 2*sqrt(3)*L/3 gave a centred-rectangular lattice)
        Lx = L
        Ly = L
        Lz = np.sqrt(3)*L
    elif pattern == 'ia3d' or pattern == 'inverted-ia3d':
        Lx = Ly = Lz = np.sqrt(6)*L
    elif pattern == 'sc' or pattern == 'inverted-sc':
        Lx = Ly = Lz = L
    elif pattern == 'bcc' or pattern == 'inverted-bcc':
        Lx = Ly = Lz = 2*np.sqrt(3)*L/3
    elif pattern == 'fcc' or pattern == 'inverted-fcc':
        Lx = Ly = Lz = np.sqrt(2)*L
    elif pattern == 'hcp' or pattern == 'inverted-hcp':
        Lx = np.sqrt(3)*L
        Ly = L
        Lz = np.sqrt(8/3)*L
    elif pattern == 'a15' or pattern == 'inverted-a15':
        Lx = Ly = Lz = 2*L
    elif pattern == 'c14' or pattern == 'inverted-c14':
        Lx, Ly, Lz = 1.947*L, 3.373*L, 3.203*L
    elif pattern == 'c15' or pattern == 'inverted-c15':
        Lx = Ly = Lz = 2.742*L
    elif pattern == 'sigma' or pattern == 'inverted-sigma':
        Lx = Ly = 3.898*L
        Lz = 2*L
    return np.array([Lx,Ly,Lz])

def crystal_g0(L,X,Y,Z,pattern,alpha):
    Lx, Ly, Lz = pattern_cell(L,pattern)
    if pattern == 'sc':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0,0,1),(0,1,1),(1,0,1),(1,1,1)]
    elif pattern == 'bcc':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0.5,0.5,0.5),(0,0,1),(0,1,1),(1,0,1),(1,1,1)]
    elif pattern == 'fcc':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0.5,0.5,0.0),(0.5,0.5,1.0),(0.5,0.0,0.5),(0.0,0.5,0.5),(1.0,0.5,0.5),(0.5,1.0,0.5),(0,0,1),(0,1,1),(1,0,1),(1,1,1)]
    elif pattern == 'hcp':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0.5,0.5,0),(1/6,0.5,0.5),(2/3,0.0,0.5),(2/3,1,0.5),(0,0,1),(0,1,1),(1,0,1),(1,1,1),(0.5,0.5,1)]
    g0 = gaussian(X,Y,Z,R[0],(Lx,Ly,Lz),alpha*L)
    for i in range(1,len(R)):
        g0 += gaussian(X,Y,Z,R[i],(Lx,Ly,Lz),alpha*L)
    
    return g0

def pattern_g0(L,X,Y,Z,pattern):
    Lx, Ly, Lz = pattern_cell(L,pattern)
    if pattern == 'lamelar':
        g0 = np.sqrt(2)*torch.cos(2*np.pi*Z/Lz)
    elif pattern == 'hex' or pattern == 'inverted-hex':
        g0 = np.sqrt(2/3.0)*(torch.cos(4*np.pi*Z/Lz)+2*torch.cos(2*np.pi*Z/Lz)*torch.cos(2*np.pi*Y/Ly))
    elif pattern == 'sc' or pattern == 'inverted-sc':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0,0,1),(0,1,1),(1,0,1),(1,1,1)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),1.0*L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L)
    elif pattern == 'bcc' or pattern == 'inverted-bcc':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0.5,0.5,0.5),(0,0,1),(0,1,1),(1,0,1),(1,1,1)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),1.0*L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L)
    elif pattern == 'fcc' or pattern == 'inverted-fcc':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0.5,0.5,0.0),(0.5,0.5,1.0),(0.5,0.0,0.5),(0.0,0.5,0.5),(1.0,0.5,0.5),(0.5,1.0,0.5),(0,0,1),(0,1,1),(1,0,1),(1,1,1)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),1.0*L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L)
    elif pattern == 'hcp' or pattern == 'inverted-hcp':
        R = [(0,0,0),(0,1,0),(1,0,0),(1,1,0),(0.5,0.5,0),(1/6,0.5,0.5),(2/3,0.0,0.5),(2/3,1,0.5),(0,0,1),(0,1,1),(1,0,1),(1,1,1),(0.5,0.5,1)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),1.0*L)
        for i in range(1,len(R)):
           g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L)
    elif pattern == 'a15' or pattern == 'inverted-a15':
        # The A15 (Cr3Si) Structure
        # from https://www.atomic-scale-physics.de/lattice/struk/a15.html
        # Positions of Si atoms
        R = [(0,0,0),(1,0,0),(0,1,0),(0,0,1),(1,1,0),(1,0,1),(0,1,1),(1,1,1),(0.5,0.5,0.5)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),L)
        # Positions of Cr atoms
        R = [(0.75,1,0.5),(0.25,1,0.5),(0.5,0.75,0),(0.5,0.25,0),(1,0.5,0.25),(0,0.5,0.25),(1,0.5,0.75),(0,0.5,0.75),(0.5,0.75,1),(0.5,0.25,1),(0.75,0,0.5),(0.25,0,0.5)]
        for i in range(len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),(1.25/1.18)*L) # ratio of vDW radius Cr/Si
    elif pattern == 'sigma' or pattern == 'inverted-sigma':
        # https://www.atomic-scale-physics.de/lattice/struk/bU.html
        # The βU (Ab) Structure
        R=[(0.061, 0.265, 0.5),
            (0.265, 0.061, 0.5),
            (0.818, 0.182, 0.23),
            (0.182, 0.818, 0.23),
            (0.0, 0.0, 0.5),
            (0.5, 0.5, 0.0),
            (0.103, 0.103, 0.0),
            (0.603, 0.397, 0.5),
            (0.397, 0.603, 0.5),
            (0.318, 0.318, 0.73),
            (0.561, 0.235, 0.0),
            (0.235, 0.561, 0.0),
            (0.367, 0.038, 0.0),
            (0.038, 0.367, 0.0),
            (0.867, 0.462, 0.5),
            (0.133, 0.538, 0.5),
            (0.538, 0.133, 0.5),
            (0.462, 0.867, 0.5),
            (0.5, 0.5, 1.0),
            (0.103, 0.103, 1.0),
            (0.318, 0.318, 0.27),
            (0.182, 0.818, 0.77),
            (0.818, 0.182, 0.77),
            (0.561, 0.235, 1.0),
            (0.235, 0.561, 1.0),
            (0.367, 0.038, 1.0),
            (0.038, 0.367, 1.0),
            (0.0, 1.0, 0.5),
            (0.735, 0.939, 0.5),
            (1.0, 0.0, 0.5),
            (0.939, 0.735, 0.5),
            (1.0, 1.0, 0.5),
            (0.897, 0.897, 0.0),
            (0.682, 0.682, 0.73),
            (0.439, 0.765, 0.0),
            (0.765, 0.439, 0.0),
            (0.633, 0.962, 0.0),
            (0.962, 0.633, 0.0),
            (0.897, 0.897, 1.0),
            (0.682, 0.682, 0.27),
            (0.439, 0.765, 1.0),
            (0.765, 0.439, 1.0),
            (0.633, 0.962, 1.0),
            (0.962, 0.633, 1.0)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),1.0*L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L)
    elif pattern == 'c14' or pattern == 'inverted-c14':
        # The MgZn2 hexagonal Laves Structure (C14)
        # https://www.atomic-scale-physics.de/lattice/struk/c14.html
        # Positions of Zn atoms
        R=[(0.0, 1.0, 0.0),
            (0.0, 1.0, 0.5),
            (0.255, 0.915, 0.25),
            (0.0, 0.83, 0.75),
            (0.0, 1.0, 1.0),
            (0.0, 0.0, 0.0),
            (0.0, 0.0, 0.5),
            (0.0, 0.17, 0.25),
            (0.255, 0.085, 0.75),
            (0.0, 0.0, 1.0),
            (0.5, 0.5, 0.0),
            (0.5, 0.5, 0.5),
            (0.245, 0.415, 0.25),
            (0.755, 0.415, 0.25),
            (0.5, 0.67, 0.25),
            (0.755, 0.585, 0.75),
            (0.245, 0.585, 0.75),
            (0.5, 0.33, 0.75),
            (0.5, 0.5, 1.0),
            (1.0, 1.0, 0.0),
            (1.0, 1.0, 0.5),
            (0.745, 0.915, 0.25),
            (1.0, 0.83, 0.75),
            (1.0, 1.0, 1.0),
            (1.0, 0.0, 0.0),
            (1.0, 0.0, 0.5),
            (1.0, 0.17, 0.25),
            (0.745, 0.085, 0.75),
            (1.0, 0.0, 1.0)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),1.0*L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L)
        # Positions of Mg atoms
        R=[(0.0, 0.667, 0.067),
            (0.0, 0.333, 0.567),
            (0.0, 0.667, 0.433),
            (0.0, 0.333, 0.933),
            (0.5, 0.833, 0.567),
            (0.5, 0.833, 0.933),
            (0.5, 0.167, 0.067),
            (0.5, 0.167, 0.433),
            (1.0, 0.667, 0.067),
            (1.0, 0.333, 0.567),
            (1.0, 0.667, 0.433),
            (1.0, 0.333, 0.933)]
        for i in range(len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),(1.6/1.33)*L) # ratio of vdW radii
    elif pattern == 'c15' or pattern == 'inverted-c15':
        # The Cu2Mg Cubic Laves Structure (C15)
        # https://www.atomic-scale-physics.de/lattice/struk/c15.html
        # Positions of Mg atoms
        R = [(1.0, 0.0, 0.0),
            (0.0, 0.0, 0.0),
            (0.5, 0.5, 0.0),
            (1.0, 1.0, 0.0),
            (0.5, 0.0, 0.5),
            (1.0, 0.5, 0.5),
            (0.75, 0.25, 0.25),
            (1.0, 0.0, 1.0),
            (0.0, 1.0, 0.0),
            (0.0, 0.5, 0.5),
            (0.5, 1.0, 0.5),
            (0.25, 0.75, 0.25),
            (0.0, 0.0, 1.0),
            (0.5, 0.5, 1.0),
            (0.25, 0.25, 0.75),
            (1.0, 1.0, 1.0),
            (0.75, 0.75, 0.75),
            (0.0, 1.0, 1.0)]
        g0 = sphere(X,Y,Z,R[0],(Lx,Ly,Lz),(1.6/1.28)*L)
        for i in range(1,len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),(1.6/1.28)*L)
        # Positions of Cu atoms
        R=[(0.375, 0.375, 0.375),
            (0.375, 0.125, 0.125),
            (0.125, 0.375, 0.125),
            (0.125, 0.125, 0.375),
            (0.875, 0.875, 0.375),
            (0.875, 0.625, 0.125),
            (0.625, 0.875, 0.125),
            (0.625, 0.625, 0.375),
            (0.875, 0.375, 0.875),
            (0.875, 0.125, 0.625),
            (0.625, 0.375, 0.625),
            (0.625, 0.125, 0.875),
            (0.375, 0.875, 0.875),
            (0.375, 0.625, 0.625),
            (0.125, 0.875, 0.625),
            (0.125, 0.625, 0.875)]
        for i in range(len(R)):
            g0 += sphere(X,Y,Z,R[i],(Lx,Ly,Lz),1.0*L) # ratio of vdW radii
    elif pattern == 'ia3d' or pattern == 'inverted-ia3d':
        g0 = np.sqrt(8.0/3)*(torch.cos(2*np.pi*X/Lx)*torch.sin(2*np.pi*Y/Ly)*torch.sin(4*np.pi*Z/Lz) + torch.sin(4*np.pi*X/Lx)*torch.cos(2*np.pi*Y/Ly)*torch.sin(2*np.pi*Z/Lz) + torch.sin(2*np.pi*X/Lx)*torch.sin(4*np.pi*Y/Ly)*torch.cos(2*np.pi*Z/Lz) ) + np.sqrt(1.0/3)*(torch.cos(4*np.pi*(X/Lx+Y/Ly)) + torch.cos(4*np.pi*(X/Lx-Y/Ly)) + torch.cos(4*np.pi*(X/Lx+Z/Lz)) + torch.cos(4*np.pi*(X/Lx-Z/Lz))+ torch.cos(4*np.pi*(Y/Ly+Z/Lz)) + torch.cos(4*np.pi*(Y/Ly-Z/Lz)))

    return g0