"""Read legacy UBC gravity and magnetic observation files."""

import numpy as np

def ubc_read(nom, type):
    """Read legacy UBC observation data and optional magnetic field metadata."""
    # UBC READ MAG OR GRAV DATA
    incl = 0
    decl = 0
    TF = 0
    nob = 0

    with open(nom, 'r') as fid:
        if type == 1:
            # MAG UBC data
            a = [float(val) for val in fid.readline().split()]
            incl, decl, TF = a
            b = [float(val) for val in fid.readline().split()]
            nob = int(fid.readline())
        elif type == 2:
            # GRAV UBC data
            nob = int(fid.readline())

    x = []
    y = []
    z = []
    d = []
    v = []

    for i in range(nob):
        w = [float(val) for val in fid.readline().split()]
        x.append(w[0])
        y.append(w[1])
        z.append(w[2])
        d.append(w[3])
        v.append(w[4])

    return x, y, z, d, v, incl, decl, TF, nob

def ubc_read_data(nom, type):
    """Read UBC observation data into preallocated coordinate and value arrays."""
    # UBC READ MAG OR GRAV DATA
    incl = 0
    decl = 0
    TF = 0
    nob = 0

    with open(nom, 'r') as fid:
        if type == 1:
            # MAG UBC data
            a = [float(val) for val in fid.readline().split()]
            incl = a[0]
            decl = a[1]
            TF = a[2]
            b = [float(val) for val in fid.readline().split()]
            nob = int(fid.readline())
        elif type == 2:
            # GRAV UBC data
            nob = int(fid.readline())
            incl = 0
            decl = 0
            TF = 0

        x = [0] * nob
        y = [0] * nob
        z = [0] * nob
        d = [0] * nob
        v = [0] * nob

        for i in range(nob):
            w = [float(val) for val in fid.readline().split()]
            x[i] = w[0]
            y[i] = w[1]
            z[i] = w[2]
            d[i] = w[3]
            v[i] = w[4]

    return x, y, z, d, v, incl, decl, TF, nob

def ubc_read_mesh(name):
    """Read a UBC mesh file and return node coordinates plus cell centers."""
    # Lecture du fichier parametre au format UBC
    # input: fichier mesh UBC
    # output: vecteurs x, y, z

    # Open the file
    with open(name, 'r') as fid:
        # Read dimensions
        nx, ny, nz = [int(val) for val in fid.readline().split()]

        # Read origin
        x0, y0, z0 = [float(val) for val in fid.readline().split()]

        v = []
        # Read variable steps
        while True:
            line = fid.readline()
            if not line:
                break
            step = [float(val) for val in line.split('*')]
            if len(step) == 1:
                v.extend(step)
            elif len(step) == 2:
                v.extend([step[1]] * int(step[0]))

    # Calculate coordinates
    x = [x0] + [x0 + sum(v[:i+1]) for i in range(nx+1)]
    y = [y0] + [y0 + sum(v[nx:nx+i+1]) for i in range(ny+1)]
    z = [z0] + [z0 - sum(v[nx+ny:nx+ny+i+1]) for i in range(nz+1)]

    # Calculate cell centers
    xc = [x[i] + 0.5 * (x[i+1] - x[i]) for i in range(nx)]
    yc = [y[i] + 0.5 * (y[i+1] - y[i]) for i in range(ny)]
    zc = [z0 - 0.5 * v[nx+ny] - sum(v[nx+ny+1:nx+ny+i+1]) for i in range(nz)]

    return x, y, z, nx, ny, nz, x0, y0, z0, xc, yc, zc


def ubc_read_model(name, nx, ny, nz):
    """Read a UBC model file and reshape it into `(nx, ny, nz)` order."""
    # Lecture du fichier modele au format UBC
    # input: fichier model.sus
    # output: sus

    print('Lecture')

    # Open the file
    with open(name, 'r') as fid:
        sus = [float(val) for val in fid.read().split()]

    sus = sus[:nx * ny * nz]  # Ensure the sus array has the correct size

    # Reshape sus into susijk
    susijk = [
        [
            [sus[k + j * nz + i * nz * ny] for k in range(nz)]
            for j in range(ny)
        ]
        for i in range(nx)
    ]

    return np.array(sus), np.array(susijk)

# Example usage:
# sus, susijk = ubc_read_model('your_model.sus', nx, ny, nz)

def ubc_write(model, nx, ny, nz, x, y, ztop, incx, incy, incz, z0):
    """Write mesh, model, and observation templates in the legacy UBC text layout."""
    print('ubc_write')

    with open('ubc_mesh.txt', 'w') as fid:
        fid.write(f'{ny} {nx} {nz}\n')
        fid.write(f'{x - 0.5 * incx:.2f} {y - 0.5 * incy:.2f} {ztop:.2f}\n')
        fid.write(f'{nx}*{incx:.2f}\n')
        fid.write(f'{ny}*{incy:.2f}\n')
        fid.write(f'{nz}*{incz:.2f}\n')

    with open('ubc_model.txt', 'w') as fid:
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    fid.write(f'{model[i, j, k]:15.6e}\n')

    with open('obg_model.txt', 'w') as fid:
        for k in range(nz):
            for i in range(nx):
                for j in range(ny):
                    fid.write(f'{model[i, j, k]}')
                fid.write('\n')
            fid.write('\n\n')

    with open('ubc_data.dat', 'w') as fid:
        fid.write(f'{nx * ny}\n')
        for i in range(nx):
            for j in range(ny):
                fid.write(f'{y+i*incy:10.2f} {x+j*incx:10.2f} {-z0:10.2f} {0:15.5e} {0:15.5e}\n')

def ubc_write_data(name, data, nx, ny, x, y, z0, data_type):
    """Write gridded data to a legacy UBC text file for the requested data type."""
    # UBC_WRITE_DATA Summary of this function goes here
    # Detailed explanation goes here

    if data_type == 1:
        with open(name, 'w') as fid:
            fid.write(f'{nx*ny}\n')
            for i in range(nx):
                for j in range(ny):
                    fid.write(f'{y[j]:.2f} {x[i]:.2f} {data[i,j]:.2f}\n')

    elif data_type == 2:
        with open(name, 'w') as fid:
            fid.write(f'{nx*ny}\n')
            for i in range(nx):
                for j in range(ny):
                    fid.write(f'{y[j]:.2f} {x[i]:.2f} {z0:.2f} {data[i,j]:.5e} {0:.5e}\n')

    else:
        print('Not the number')

# Example usage:
# ubc_write_data('your_output.dat', your_data, nx, ny, x, y, z0, data_type)

def ubc_write_model(name, susijk, nx, ny, nz):
    """Write a `(nx, ny, nz)` property volume to a legacy UBC model file."""
    # Ecriture du fichier modele au format UBC
    # input: fichier susijk
    # output: name

    # print('writing model')

    with open(name, 'w') as fid:
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    fid.write(f'{susijk[i, j, k]:.5e}\n')

# Example usage:
# ubc_write_model('your_output.sus', your_susijk, nx, ny, nz)

def ubc_spectrum(name, model, nx, ny, nz, x, y, ztop, incx, incy, incz, z0, Ix, Iy):
    """Write mesh and model files for spectrum-based UBC diagnostic workflows."""
    # UBC_WRITE_MESH Summary of this function goes here
    # Detailed explanation goes here

    with open(f'ubc_mesh_spect_Ix{Ix}_Iy{Iy}{name}.txt', 'w') as fid:
        fid.write(f'{ny} {nx} {nz}\n')
        fid.write(f'{min(x):.2f} {min(y):.2f} {ztop:.2f}\n')
        # axis-consistent metric spans for rectangular grids
        fid.write(f'{nx * incx:.2f}\n')
        fid.write(f'{ny * incy:.2f}\n')
        fid.write(f'{nz * incz:.2f}\n')

    with open(f'ubc_model_spect_Ix{Ix}_Iy{Iy}{name}.txt', 'w') as fid:
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    fid.write(f'{model[i, j, k]:.6e}\n')

# Example usage:
# ubc_spectrum('your_name', your_model, nx, ny, nz, x, y, ztop, incx, incy, incz, z0, Ix, Iy)

