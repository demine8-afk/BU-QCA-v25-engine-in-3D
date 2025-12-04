import numpy as np


class BUQCAEngine3D:
    """
    BU-QCA v25 engine in 3D (dimension-aware, with U(1)-like links,
    Maxwell-like gauge dynamics, and 2- or 4-component spinors).

    Core features:
      - Local, causal, unitary Dirac-like quantum walk on a periodic
        cubic lattice (Nx, Ny, Nz).
      - Two spinor sectors per site: visible (vis) and hidden (hid),
        each with spin_dim components (2 or 4).
      - Dynamical scalar geometry fields A(x), N(x).
      - Hard-horizon law: when N(x) <= N_cut, vis/hid mix locally.
      - U(1)-like link fields Ux,Uy,Uz on lattice edges
        (gauge-covariant quantum walk).
      - Dynamical electric fields Ex,Ey,Ez and magnetic fields from
        plaquettes (Wilson loops).
      - Maxwell-like gauge update:
            ∂_t E = curl B - alpha_E * j - gamma_E * E,
            U <- U * exp(-i dt_gauge E),
        where j is the visible-sector U(1) current with charge q.
      - Optional backreaction of EM energy density into geometry.
      - Two geometry modes:
            step_geometry()      : overdamped / gradient-flow,
            step_geometry_wave(): second-order wave-like dynamics.
    """

    def __init__(self, Nx, Ny, Nz,
                 spin_dim=2,
                 # visible coin
                 theta_0_vis=np.pi / 4,
                 kappa_A_vis=0.0,
                 kappa_N_vis=0.0,
                 # hidden coin (geometry-dependent)
                 theta_0_hid=0.0,
                 kappa_A_hid=0.0,
                 kappa_N_hid=0.0,
                 # geometry flow (visible sources)
                 alpha_g=1.0,
                 mu=0.2,
                 alpha_t=1.0,
                 nu=0.2,
                 # geometry flow (hidden sources)
                 alpha_g_hid=0.0,
                 alpha_t_hid=0.0,
                 # horizon
                 N_cut=0.5,
                 phi_horizon=np.pi / 2,
                 # time steps
                 dt=1.0,
                 dtau=0.01,
                 # geometry diffusion
                 D_A=0.0,
                 D_N=0.0,
                 # horizon backreaction in N
                 beta_N=0.0,
                 # gauge dynamics
                 charge=1.0,
                 alpha_E=0.0,
                 gamma_E=0.0,
                 alpha_em_A=0.0,
                 alpha_em_N=0.0,
                 dt_gauge=None,
                 # geometry wave damping (for step_geometry_wave)
                 gamma_A=0.0,
                 gamma_N=0.0):

        self.Nx = int(Nx)
        self.Ny = int(Ny)
        self.Nz = int(Nz)
        self.shape = (self.Nx, self.Ny, self.Nz)

        # spinor dimension
        self.spin_dim = int(spin_dim)
        if self.spin_dim % 2 != 0 or self.spin_dim < 2:
            raise ValueError("spin_dim must be an even integer >= 2")

        # visible coin vs geometry
        self.theta_0_vis = float(theta_0_vis)
        self.kappa_A_vis = float(kappa_A_vis)
        self.kappa_N_vis = float(kappa_N_vis)

        # hidden coin vs geometry
        self.theta_0_hid = float(theta_0_hid)
        self.kappa_A_hid = float(kappa_A_hid)
        self.kappa_N_hid = float(kappa_N_hid)

        # geometry flow (visible)
        self.alpha_g = float(alpha_g)
        self.mu = float(mu)
        self.alpha_t = float(alpha_t)
        self.nu = float(nu)

        # geometry flow (hidden)
        self.alpha_g_hid = float(alpha_g_hid)
        self.alpha_t_hid = float(alpha_t_hid)

        # diffusion-like geometry terms
        self.D_A = float(D_A)
        self.D_N = float(D_N)

        # horizon backreaction in N
        self.beta_N = float(beta_N)

        # horizon parameters
        self.N_cut = float(N_cut)
        self.phi_horizon = float(phi_horizon)

        # time steps
        self.dt = float(dt)
        self.dtau = float(dtau)
        self.dt_gauge = float(dt_gauge) if dt_gauge is not None else self.dt

        # gauge parameters
        self.charge = float(charge)
        self.alpha_E = float(alpha_E)
        self.gamma_E = float(gamma_E)
        self.alpha_em_A = float(alpha_em_A)
        self.alpha_em_N = float(alpha_em_N)

        # geometry wave damping
        self.gamma_A = float(gamma_A)
        self.gamma_N = float(gamma_N)

        # spinors: (Nx,Ny,Nz,spin_dim)
        self.PSI_vis = np.zeros(self.shape + (self.spin_dim,),
                                dtype=np.complex128)
        self.PSI_hid = np.zeros(self.shape + (self.spin_dim,),
                                dtype=np.complex128)

        # initial visible left component
        self.PSI_vis[..., 0] = 1.0 + 0.0j
        self._normalize_total()

        # geometry fields
        self.A = np.ones(self.shape, dtype=np.float64)
        self.N = np.ones(self.shape, dtype=np.float64)

        # geometry "velocities" for wave-like update
        self.A_dot = np.zeros(self.shape, dtype=np.float64)
        self.N_dot = np.zeros(self.shape, dtype=np.float64)

        # floors
        self.A_min = 1e-6
        self.N_min = 1e-6

        # U(1) link fields
        self.Ux = np.ones(self.shape, dtype=np.complex128)
        self.Uy = np.ones(self.shape, dtype=np.complex128)
        self.Uz = np.ones(self.shape, dtype=np.complex128)

        # electric fields
        self.Ex = np.zeros(self.shape, dtype=np.float64)
        self.Ey = np.zeros(self.shape, dtype=np.float64)
        self.Ez = np.zeros(self.shape, dtype=np.float64)

        # buffers
        self._tmp_vis = np.zeros_like(self.PSI_vis)
        self._tmp_hid = np.zeros_like(self.PSI_hid)

        # active axes (dimension-awareness)
        active_axes = []
        if self.Nx > 1:
            active_axes.append(0)
        if self.Ny > 1:
            active_axes.append(1)
        if self.Nz > 1:
            active_axes.append(2)
        self._active_axes = tuple(active_axes)

        # cached angles & horizon profile
        self._theta_vis_cache = None
        self._theta_hid_cache = None
        self._G_cache = None
        self._update_geometry_cache()

    # ==================== normalization ====================

    def _normalize_total(self):
        total2 = (np.sum(np.abs(self.PSI_vis)**2) +
                  np.sum(np.abs(self.PSI_hid)**2))
        if total2 > 1e-30:
            f = 1.0 / np.sqrt(total2)
            self.PSI_vis *= f
            self.PSI_hid *= f

    # ==================== geometry cache ====================

    def _update_geometry_cache(self):
        A_safe = np.maximum(self.A, self.A_min)
        N_safe = np.maximum(self.N, self.N_min)

        # visible coin angle
        self._theta_vis_cache = (
            self.theta_0_vis
            + self.kappa_A_vis * (1.0 / A_safe - 1.0)
            + self.kappa_N_vis * (1.0 / N_safe - 1.0)
        )

        # hidden coin angle
        self._theta_hid_cache = (
            self.theta_0_hid
            + self.kappa_A_hid * (1.0 / A_safe - 1.0)
            + self.kappa_N_hid * (1.0 / N_safe - 1.0)
        )

        # horizon profile
        if self.phi_horizon != 0.0:
            G = np.zeros(self.shape, dtype=np.float64)
            mask = N_safe <= self.N_cut
            G[mask] = self.phi_horizon
            self._G_cache = G
        else:
            self._G_cache = None

    # ==================== coin ====================

    def _apply_coin_local(self, psi, theta_eff):
        """
        psi: (..., spin_dim), theta_eff: array (Nx,Ny,Nz) or scalar.
        For spin_dim=2: psi = [L, R].
        For spin_dim=4: psi = [L_up, L_down, R_up, R_down].
        Apply C(theta) in (L,R) for each spin component independently.
        """
        theta_eff = np.asarray(theta_eff)
        cos_th = np.cos(theta_eff)[..., np.newaxis]
        sin_th = np.sin(theta_eff)[..., np.newaxis]

        half = self.spin_dim // 2
        psi_L = psi[..., :half]
        psi_R = psi[..., half:]

        new_L = cos_th * psi_L - 1j * sin_th * psi_R
        new_R = -1j * sin_th * psi_L + cos_th * psi_R

        psi[..., :half] = new_L
        psi[..., half:] = new_R

    # ==================== gauge-covariant shifts ====================

    def _shift_x_gauge(self, psi_src, psi_out):
        half = self.spin_dim // 2
        L_src = psi_src[..., :half]
        R_src = psi_src[..., half:]
        Ux = self.Ux

        L_shift = np.roll(L_src, -1, axis=0)
        L_new = np.conj(Ux)[..., np.newaxis] * L_shift

        R_shift = np.roll(R_src, +1, axis=0)
        Ux_back = np.roll(Ux, +1, axis=0)
        R_new = Ux_back[..., np.newaxis] * R_shift

        psi_out[..., :half] = L_new
        psi_out[..., half:] = R_new

    def _shift_y_gauge(self, psi_src, psi_out):
        half = self.spin_dim // 2
        L_src = psi_src[..., :half]
        R_src = psi_src[..., half:]
        Uy = self.Uy

        L_shift = np.roll(L_src, -1, axis=1)
        L_new = np.conj(Uy)[..., np.newaxis] * L_shift

        R_shift = np.roll(R_src, +1, axis=1)
        Uy_back = np.roll(Uy, +1, axis=1)
        R_new = Uy_back[..., np.newaxis] * R_shift

        psi_out[..., :half] = L_new
        psi_out[..., half:] = R_new

    def _shift_z_gauge(self, psi_src, psi_out):
        half = self.spin_dim // 2
        L_src = psi_src[..., :half]
        R_src = psi_src[..., half:]
        Uz = self.Uz

        L_shift = np.roll(L_src, -1, axis=2)
        L_new = np.conj(Uz)[..., np.newaxis] * L_shift

        R_shift = np.roll(R_src, +1, axis=2)
        Uz_back = np.roll(Uz, +1, axis=2)
        R_new = Uz_back[..., np.newaxis] * R_shift

        psi_out[..., :half] = L_new
        psi_out[..., half:] = R_new

    # ==================== plaquettes & magnetic field ====================

    def plaquette_xy(self):
        Ux = self.Ux
        Uy = self.Uy

        Ux_here = Ux
        Uy_xp = np.roll(Uy, -1, axis=0)
        Ux_yp_dag = np.conj(np.roll(Ux, -1, axis=1))
        Uy_dag = np.conj(Uy)

        return Ux_here * Uy_xp * Ux_yp_dag * Uy_dag

    def plaquette_xz(self):
        Ux = self.Ux
        Uz = self.Uz

        Ux_here = Ux
        Uz_xp = np.roll(Uz, -1, axis=0)
        Ux_zp_dag = np.conj(np.roll(Ux, -1, axis=2))
        Uz_dag = np.conj(Uz)

        return Ux_here * Uz_xp * Ux_zp_dag * Uz_dag

    def plaquette_yz(self):
        Uy = self.Uy
        Uz = self.Uz

        Uy_here = Uy
        Uz_yp = np.roll(Uz, -1, axis=1)
        Uy_zp_dag = np.conj(np.roll(Uy, -1, axis=2))
        Uz_dag = np.conj(Uz)

        return Uy_here * Uz_yp * Uy_zp_dag * Uz_dag

    def magnetic_field(self):
        P_xy = self.plaquette_xy()
        P_xz = self.plaquette_xz()
        P_yz = self.plaquette_yz()

        Bz = np.angle(P_xy)
        By = -np.angle(P_xz)
        Bx = np.angle(P_yz)

        return Bx, By, Bz

    # ==================== laplacian ====================

    def _laplacian_3d(self, field):
        return (
            np.roll(field, +1, axis=0) + np.roll(field, -1, axis=0) +
            np.roll(field, +1, axis=1) + np.roll(field, -1, axis=1) +
            np.roll(field, +1, axis=2) + np.roll(field, -1, axis=2)
            - 6.0 * field
        )

    # ==================== EM energy ====================

    def _em_energy_density(self):
        E2 = self.Ex**2 + self.Ey**2 + self.Ez**2
        Bx, By, Bz = self.magnetic_field()
        B2 = Bx**2 + By**2 + Bz**2
        return 0.5 * (E2 + B2)

    # ==================== horizon mixing ====================

    def _apply_horizon_mixing(self):
        if self._G_cache is None:
            return
        phi = self._G_cache * self.dt
        cos_phi = np.cos(phi)[..., np.newaxis]
        sin_phi = np.sin(phi)[..., np.newaxis]

        vis = self.PSI_vis
        hid = self.PSI_hid

        vis_new = cos_phi * vis - 1j * sin_phi * hid
        hid_new = -1j * sin_phi * vis + cos_phi * hid

        self.PSI_vis[:] = vis_new
        self.PSI_hid[:] = hid_new

    # ==================== quantum step ====================

    def step_quantum(self):
        theta_v = self._theta_vis_cache
        theta_h = self._theta_hid_cache

        # visible
        for ax in self._active_axes:
            self._apply_coin_local(self.PSI_vis, theta_v)
            if ax == 0:
                self._shift_x_gauge(self.PSI_vis, self._tmp_vis)
            elif ax == 1:
                self._shift_y_gauge(self.PSI_vis, self._tmp_vis)
            else:
                self._shift_z_gauge(self.PSI_vis, self._tmp_vis)
            self.PSI_vis[:] = self._tmp_vis

        # hidden
        for ax in self._active_axes:
            self._apply_coin_local(self.PSI_hid, theta_h)
            if ax == 0:
                self._shift_x_gauge(self.PSI_hid, self._tmp_hid)
            elif ax == 1:
                self._shift_y_gauge(self.PSI_hid, self._tmp_hid)
            else:
                self._shift_z_gauge(self.PSI_hid, self._tmp_hid)
            self.PSI_hid[:] = self._tmp_hid

        # horizon mixing
        self._apply_horizon_mixing()

        # renorm
        self._normalize_total()

    # ==================== geometry step (overdamped) ====================

    def step_geometry(self):
        rho_vis2 = self.density_visible()
        rho_hid2 = self.density_hidden()

        A_safe = np.maximum(self.A, self.A_min)
        N_safe = np.maximum(self.N, self.N_min)

        src_A = self.alpha_g * rho_vis2 + self.alpha_g_hid * rho_hid2
        src_N = self.alpha_t * rho_vis2 + self.alpha_t_hid * rho_hid2

        dA_local = -src_A + self.mu * (1.0 / A_safe - 1.0)
        dN_local = -src_N + self.nu * (1.0 / N_safe - 1.0)

        if self.alpha_em_A != 0.0 or self.alpha_em_N != 0.0:
            T_em = self._em_energy_density()
            dA_local -= self.alpha_em_A * T_em
            dN_local -= self.alpha_em_N * T_em

        if self.D_A != 0.0:
            dA = dA_local + self.D_A * self._laplacian_3d(A_safe)
        else:
            dA = dA_local

        if self.D_N != 0.0:
            dN = dN_local + self.D_N * self._laplacian_3d(N_safe)
        else:
            dN = dN_local

        if self.beta_N != 0.0:
            overlap = np.real(np.sum(np.conj(self.PSI_vis) * self.PSI_hid, axis=-1))
            mask_hor = (N_safe <= self.N_cut)
            dN += self.beta_N * overlap * mask_hor

        max_rel = 0.1
        step_A = np.clip(self.dtau * dA, -max_rel * A_safe, max_rel * A_safe)
        step_N = np.clip(self.dtau * dN, -max_rel * N_safe, max_rel * N_safe)

        self.A = np.maximum(A_safe + step_A, self.A_min)
        self.N = np.maximum(N_safe + step_N, self.N_min)

        self._update_geometry_cache()

    # ==================== geometry step (wave-like, optional) ====================

    def step_geometry_wave(self):
        """
        Second-order (wave-like) update for A,N:
          ∂² A/∂t² + gamma_A ∂A/∂t = D_A ∇² A + forces_A
          ∂² N/∂t² + gamma_N ∂N/∂t = D_N ∇² N + forces_N
        Uses dtau as time step.
        """
        rho_vis2 = self.density_visible()
        rho_hid2 = self.density_hidden()

        A_safe = np.maximum(self.A, self.A_min)
        N_safe = np.maximum(self.N, self.N_min)

        src_A = self.alpha_g * rho_vis2 + self.alpha_g_hid * rho_hid2
        src_N = self.alpha_t * rho_vis2 + self.alpha_t_hid * rho_hid2

        force_A = -src_A + self.mu * (1.0 / A_safe - 1.0)
        force_N = -src_N + self.nu * (1.0 / N_safe - 1.0)

        if self.alpha_em_A != 0.0 or self.alpha_em_N != 0.0:
            T_em = self._em_energy_density()
            force_A -= self.alpha_em_A * T_em
            force_N -= self.alpha_em_N * T_em

        if self.D_A != 0.0:
            force_A += self.D_A * self._laplacian_3d(A_safe)
        if self.D_N != 0.0:
            force_N += self.D_N * self._laplacian_3d(N_safe)

        if self.beta_N != 0.0:
            overlap = np.real(np.sum(np.conj(self.PSI_vis) * self.PSI_hid, axis=-1))
            mask_hor = (N_safe <= self.N_cut)
            force_N += self.beta_N * overlap * mask_hor

        dt = self.dtau

        self.A_dot += dt * (force_A - self.gamma_A * self.A_dot)
        self.N_dot += dt * (force_N - self.gamma_N * self.N_dot)

        self.A = np.maximum(A_safe + dt * self.A_dot, self.A_min)
        self.N = np.maximum(N_safe + dt * self.N_dot, self.N_min)

        self._update_geometry_cache()

    # ==================== current & gauge step ====================

    def current_density(self):
        """
        Compute a U(1) current from the visible sector:
          j_x ~ q * Im[ ψ_vis† Ux ψ_vis(x+e_x) ], etc.
        Returns:
          jx, jy, jz : arrays (Nx,Ny,Nz).
        """
        psi = self.PSI_vis

        psi_here = psi

        # x
        psi_xp = np.roll(psi_here, -1, axis=0)
        jx_c = np.sum(np.conj(psi_here) *
                      (self.Ux[..., np.newaxis] * psi_xp),
                      axis=-1)
        jx = np.imag(jx_c)

        # y
        psi_yp = np.roll(psi_here, -1, axis=1)
        jy_c = np.sum(np.conj(psi_here) *
                      (self.Uy[..., np.newaxis] * psi_yp),
                      axis=-1)
        jy = np.imag(jy_c)

        # z
        psi_zp = np.roll(psi_here, -1, axis=2)
        jz_c = np.sum(np.conj(psi_here) *
                      (self.Uz[..., np.newaxis] * psi_zp),
                      axis=-1)
        jz = np.imag(jz_c)

        q = self.charge
        return q * jx, q * jy, q * jz

    def step_gauge(self):
        """
        Maxwell-like update:
          ∂E/∂t = curl B - alpha_E * j - gamma_E * E,
          U <- U * exp(-i dt_gauge E),
        where j is current_density().
        """
        if self.alpha_E == 0.0 and self.gamma_E == 0.0:
            return

        jx, jy, jz = self.current_density()
        Bx, By, Bz = self.magnetic_field()

        dtg = self.dt_gauge

        curl_B_x = (np.roll(Bz, +1, axis=1) - Bz) - (np.roll(By, +1, axis=2) - By)
        curl_B_y = (np.roll(Bx, +1, axis=2) - Bx) - (np.roll(Bz, +1, axis=0) - Bz)
        curl_B_z = (np.roll(By, +1, axis=0) - By) - (np.roll(Bx, +1, axis=1) - Bx)

        dEx = curl_B_x - self.alpha_E * jx - self.gamma_E * self.Ex
        dEy = curl_B_y - self.alpha_E * jy - self.gamma_E * self.Ey
        dEz = curl_B_z - self.alpha_E * jz - self.gamma_E * self.Ez

        self.Ex += dtg * dEx
        self.Ey += dtg * dEy
        self.Ez += dtg * dEz

        self.Ux *= np.exp(-1j * dtg * self.Ex)
        self.Uy *= np.exp(-1j * dtg * self.Ey)
        self.Uz *= np.exp(-1j * dtg * self.Ez)

        self.Ux /= np.abs(self.Ux) + 1e-30
        self.Uy /= np.abs(self.Uy) + 1e-30
        self.Uz /= np.abs(self.Uz) + 1e-30

    # ==================== observables ====================

    def density_visible(self):
        return np.sum(np.abs(self.PSI_vis)**2, axis=-1)

    def density_hidden(self):
        return np.sum(np.abs(self.PSI_hid)**2, axis=-1)

    def density_total(self):
        return self.density_visible() + self.density_hidden()

    def norm_visible(self):
        return float(np.sum(np.abs(self.PSI_vis)**2))

    def norm_hidden(self):
        return float(np.sum(np.abs(self.PSI_hid)**2))

    def norm_total(self):
        return self.norm_visible() + self.norm_hidden()

    def norm_squared(self):
        return self.norm_total()

    def capture_fraction(self):
        return self.norm_hidden()

    def lapse_profile(self):
        return self.N.copy()

    def metric_profile(self):
        return self.A.copy()

    def coupling_profile(self):
        if self._G_cache is not None:
            return self._G_cache.copy()
        return np.zeros(self.shape, dtype=np.float64)

    def em_energy_profile(self):
        return self._em_energy_density().copy()

    def gauss_violation(self):
        """
        Diagnostic:
          div E - alpha_E * q * rho_vis  -> should be ~ 0 in continuum Maxwell.
        """
        div_E = ((np.roll(self.Ex, -1, axis=0) - self.Ex) +
                 (np.roll(self.Ey, -1, axis=1) - self.Ey) +
                 (np.roll(self.Ez, -1, axis=2) - self.Ez))
        rho = self.charge * self.density_visible()
        return div_E - self.alpha_E * rho

    def poynting_vector(self):
        Bx, By, Bz = self.magnetic_field()
        Sx = self.Ey * Bz - self.Ez * By
        Sy = self.Ez * Bx - self.Ex * Bz
        Sz = self.Ex * By - self.Ey * Bx
        return Sx, Sy, Sz

    def spin_density(self):
        """
        Toy spin-z density for visible sector (only if spin_dim >= 4):
          S_z = (|L_up|^2 - |L_dn|^2) + (|R_up|^2 - |R_dn|^2).
        """
        if self.spin_dim < 4:
            return None
        psi = self.PSI_vis
        L_up = np.abs(psi[..., 0])**2
        L_dn = np.abs(psi[..., 1])**2
        R_up = np.abs(psi[..., 2])**2
        R_dn = np.abs(psi[..., 3])**2
        return (L_up - L_dn) + (R_up - R_dn)

    # ==================== Wilson loop ====================

    def wilson_loop(self, path):
        """
        Compute Wilson loop (product of link variables along a given path).

        path: iterable of (x,y,z,direction), direction in {+x,-x,+y,-y,+z,-z}.
        """
        W = 1.0 + 0.0j
        Nx, Ny, Nz = self.Nx, self.Ny, self.Nz
        for (x, y, z, d) in path:
            x %= Nx
            y %= Ny
            z %= Nz
            if d == '+x':
                W *= self.Ux[x, y, z]
            elif d == '-x':
                W *= np.conj(self.Ux[(x - 1) % Nx, y, z])
            elif d == '+y':
                W *= self.Uy[x, y, z]
            elif d == '-y':
                W *= np.conj(self.Uy[x, (y - 1) % Ny, z])
            elif d == '+z':
                W *= self.Uz[x, y, z]
            elif d == '-z':
                W *= np.conj(self.Uz[x, y, (z - 1) % Nz])
            else:
                raise ValueError(f"Unknown direction {d!r}")
        return W

    # ==================== gauge helpers ====================

    def reset_gauge(self):
        self.Ux[:] = 1.0 + 0.0j
        self.Uy[:] = 1.0 + 0.0j
        self.Uz[:] = 1.0 + 0.0j
        self.Ex[:] = 0.0
        self.Ey[:] = 0.0
        self.Ez[:] = 0.0

    def set_random_gauge(self, amplitude=0.1, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        phi_x = rng.uniform(-amplitude, amplitude, size=self.shape)
        phi_y = rng.uniform(-amplitude, amplitude, size=self.shape)
        phi_z = rng.uniform(-amplitude, amplitude, size=self.shape)
        self.Ux[:] = np.exp(1j * phi_x)
        self.Uy[:] = np.exp(1j * phi_y)
        self.Uz[:] = np.exp(1j * phi_z)
        self.Ex[:] = 0.0
        self.Ey[:] = 0.0
        self.Ez[:] = 0.0

    # ==================== state helpers ====================

    def get_state(self):
        return (self.PSI_vis.copy(),
                self.PSI_hid.copy(),
                self.A.copy(),
                self.N.copy(),
                self.Ux.copy(),
                self.Uy.copy(),
                self.Uz.copy(),
                self.Ex.copy(),
                self.Ey.copy(),
                self.Ez.copy(),
                self.A_dot.copy(),
                self.N_dot.copy())

    def set_state(self, PSI_vis, PSI_hid, A, N,
                  Ux=None, Uy=None, Uz=None,
                  Ex=None, Ey=None, Ez=None,
                  A_dot=None, N_dot=None):
        self.PSI_vis[:] = PSI_vis
        self.PSI_hid[:] = PSI_hid
        self.A[:] = A
        self.N[:] = N
        if Ux is not None:
            self.Ux[:] = Ux
        if Uy is not None:
            self.Uy[:] = Uy
        if Uz is not None:
            self.Uz[:] = Uz
        if Ex is not None:
            self.Ex[:] = Ex
        if Ey is not None:
            self.Ey[:] = Ey
        if Ez is not None:
            self.Ez[:] = Ez
        if A_dot is not None:
            self.A_dot[:] = A_dot
        if N_dot is not None:
            self.N_dot[:] = N_dot
        self._update_geometry_cache()

    def reset(self):
        self.PSI_vis[:] = 0.0 + 0.0j
        self.PSI_vis[..., 0] = 1.0 + 0.0j
        self.PSI_hid[:] = 0.0 + 0.0j
        self._normalize_total()
        self.A[:] = 1.0
        self.N[:] = 1.0
        self.A_dot[:] = 0.0
        self.N_dot[:] = 0.0
        self.reset_gauge()
        self._update_geometry_cache()

    # ==================== init helpers ====================

    def init_gaussian(self, center=None, sigma=5.0,
                      k_vec=(0.0, 0.0, 0.0),
                      component="left", sector="visible"):
        if center is None:
            center = (self.Nx // 2, self.Ny // 2, self.Nz // 2)

        psi = self.PSI_vis if sector == "visible" else self.PSI_hid
        psi[:] = 0.0 + 0.0j

        x = np.arange(self.Nx)[:, None, None]
        y = np.arange(self.Ny)[None, :, None]
        z = np.arange(self.Nz)[None, None, :]

        cx, cy, cz = center
        dx = x - cx
        dy = y - cy
        dz = z - cz

        dx = np.where(dx > self.Nx // 2, dx - self.Nx, dx)
        dx = np.where(dx < -self.Nx // 2, dx + self.Nx, dx)
        dy = np.where(dy > self.Ny // 2, dy - self.Ny, dy)
        dy = np.where(dy < -self.Ny // 2, dy + self.Ny, dy)
        dz = np.where(dz > self.Nz // 2, dz - self.Nz, dz)
        dz = np.where(dz < -self.Nz // 2, dz + self.Nz, dz)

        r2 = dx**2 + dy**2 + dz**2
        envelope = np.exp(-r2 / (2.0 * sigma**2))

        kx, ky, kz = k_vec
        phase = np.exp(1j * (kx * x + ky * y + kz * z))

        amp = envelope * phase

        if self.spin_dim == 2:
            if component == "left":
                psi[..., 0] = amp
            elif component == "right":
                psi[..., 1] = amp
            else:
                psi[..., 0] = amp / np.sqrt(2.0)
                psi[..., 1] = amp / np.sqrt(2.0)
        else:
            if component == "left":
                psi[..., 0] = amp      # L_up
            elif component == "right":
                psi[..., self.spin_dim // 2] = amp  # R_up
            else:
                psi[...] = amp[..., None] / np.sqrt(self.spin_dim)

        self._normalize_total()

    def init_delta(self, site=None, component="left", sector="visible"):
        if site is None:
            site = (self.Nx // 2, self.Ny // 2, self.Nz // 2)
        ix, iy, iz = site

        self.PSI_vis[:] = 0.0 + 0.0j
        self.PSI_hid[:] = 0.0 + 0.0j

        psi = self.PSI_vis if sector == "visible" else self.PSI_hid

        if component == "left":
            idx = 0
        else:
            idx = self.spin_dim // 2

        psi[ix, iy, iz, idx] = 1.0 + 0.0j
        self._normalize_total()