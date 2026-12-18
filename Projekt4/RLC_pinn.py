import time
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import copy

def plot_signals(signals, t_axis = None, labels=None, points=None, pointlabels=None):
    fig, ax = plt.subplots()
    for s, sig in enumerate(signals):
        if t_axis is None:
            t_axis = np.linspace(0.,1., num=len(sig), endpoint=True)
        ax.plot(t_axis, sig, label=labels[s])
    if points is not None:
        for p, pts in enumerate(points):
            ax.scatter(pts[0], pts[1], marker='x', label=pointlabels[p])
    if labels is not None or pointlabels is not None: ax.legend()
    plt.show()


class RLC_solver:
    def __init__(self, R, L, C, dt, params=None):
        self.dt = dt
        self.alpha = R/L/2.
        self.omega0 = 1/np.sqrt(L*C)  # eigenfrequency
        self.omegaD = np.sqrt(self.omega0**2-self.alpha**2)
        self.c1 = self.dt*self.alpha
        self.c2 = (self.dt*self.omega0)**2
        self.c3 = L/self.dt
        self.c4 = R + self.c3
        self.R = R
        self.L = L
        self.C = C

    def start_iterations(self, i0, Uc):
        """
        Uc = initial voltage on capacitor:
        I R + L dI/dt - Uc = 0

        - discretization:
        I_t R + (I_t - It-1)/dt L - Uc = 0

        - relation for I_t:
        I_t = (It-1 L/dt + Uc)/(R + l/dt)

        """

        return (i0*self.c3 + Uc)/self.c4

    def f(self, im1, i0):
        """
        A nice review on RLC circuit:
        https://esezam.okno.pw.edu.pl/mod/book/tool/print/index.php?id=26

        - RLC in a language of 2nd order differential equation describing capacitor discharge
        d^2I/dt2 + R/L dI/dt + I/(LC) = 0

        - discretization = replacing derivatives by finite differences:
        (Rdt/L/2 + 1) I_t+1 + (dt^2/L/C-2) I_t - (Rdt/L/2 - 1) I_t-1  = 0

        - thus, numerical recipe is:
        I_t+1 = (Rdt/L/2 - 1)/(Rdt/L/2 + 1) I_t-1 - (dt^2/L/C-2)/(Rdt/L/2 + 1) I_t

        """
        return im1*(self.c1-1.)/(self.c1+1.) - i0*(self.c2-2.)/(self.c1+1.)

    def V_l(self, it, mode='sim'):
        if mode == 'pred':
            self.params = torch.tensor(self.params).cpu().numpy()
        vl = [self.L(it[t+1], *self.params)*(it[t+2]-it[t])/self.dt/2. for t in range(len(it)-2)]
        return np.concatenate(([vl[0]], vl, [vl[-1]]))

    def step(self, im1, i0):
        return i0, self.f(im1, i0)

    def run_simulation(self, initial_cond, no_steps=1000):
        [im1, i0] = initial_cond
        it = [im1,i0]
        # iterate subseqent time-steps
        for _ in range(no_steps):
            im1, i0 = self.step(im1, i0)
            it.append(im1)
        return np.array(it)

    def LinearRLC_solution(self, no_steps=1000):
        return np.array([np.sin(self.omegaD*it*self.dt)*np.exp(-self.alpha*it*self.dt) for it in range(no_steps+2)])

# let's start with numerical solution
dt = 1.e-2
solver = RLC_solver(.1, 1., 1., dt)

im1 = 0.
Uc0 = 2.
no_timesteps = 2000
i0 = solver.start_iterations(im1, Uc0)
it = solver.run_simulation([im1, i0], no_steps=no_timesteps)
it_analytic = solver.LinearRLC_solution(no_steps=no_timesteps)

plot_signals([it, it_analytic*2.],
                  labels = ['numerics', 'analytics'],
                  t_axis = np.linspace(0.,no_timesteps*dt, num=no_timesteps+2, endpoint=True))

# define NN estimator
def build_mlp(layer_sizes=[1,256,128,64,32,1], regularization=None, activation='tanh', output='linear', dropout_rate=0.2):

    layers = []
    for i in range(len(layer_sizes) - 2):
        linear_layer = nn.Linear(layer_sizes[i], layer_sizes[i+1])

        # assign most suitable initialization for activation functions
        if activation == 'relu':
            nn.init.kaiming_normal_(linear_layer.weight,
                                    mode='fan_in', nonlinearity='relu')
        elif activation == 'tanh':
            nn.init.xavier_uniform_(linear_layer.weight)
        else:
            nn.init.kaiming_normal_(linear_layer.weight,
                                    mode='fan_in', nonlinearity='leaky_relu')
        # Add the initialized linear layer to the model
        layers.append(linear_layer)

        if regularization == 'batch_normalization':
            layers.append(nn.BatchNorm1d(layer_sizes[i+1]))
        elif regularization == 'dropout':
            layers.append(nn.Dropout(p=dropout_rate))

        if activation == 'relu':
            layers.append(nn.ReLU())
        elif activation == 'tanh':
            layers.append(nn.Tanh())
        else:
            layers.append(nn.LeakyReLU())

    linear_layer = nn.Linear(layer_sizes[-2], layer_sizes[-1])
    nn.init.xavier_uniform_(linear_layer.weight)
    layers.append(linear_layer)
    if output == 'lrelu':
        layers.append(nn.LeakyReLU())
    elif output == 'tanh':
        layers.append(nn.Tanh())
    #layers.append(nn.Softmax(dim=1))
    model = nn.Sequential(*layers)
    return model

class NN_solver:

    def __init__(self, predictor, solver, data, collocation_points):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.predictor = predictor.to(self.device)
        self.solver = solver
        self.data_points = torch.from_numpy(data[0]).to(torch.float32).view(-1,1).to(self.device)
        self.data_values = torch.from_numpy(data[1]).to(torch.float32).view(-1,1).to(self.device)
        self.collocation_points = torch.from_numpy(collocation_points).to(torch.float32).view(-1,1).requires_grad_(True).to(self.device)

    def ip_nn(self, t):
        im1 = self.predictor(t-self.solver.dt) #self.solver.dt)#torch.tensor(self.solver.dt))
        i0 = self.predictor(t)
        return self.solver.f(im1, i0)

    def f_nn(self, t):
        # compare prediction obrained using ip_nn and direct nn prediction for t+1
        t = t * self.solver.dt
        ip = self.ip_nn(t)
        return self.predictor(t+self.solver.dt) - ip

    def f_nn0(self, t):
        t = t * self.solver.dt
        dt = self.solver.dt

        tp = t + dt
        tm = t - dt

        i = self.predictor(t)
        ip = self.predictor(tp)
        im = self.predictor(tm)

        didt = (ip - im) / (2 * dt)
        di2dt2 = (ip - 2. * i + im) / dt**2

        return di2dt2 + didt * self.solver.R / self.solver.L + i / (self.solver.L * self.solver.C)

    def f_nn1(self, t):
        t = t * self.solver.dt
        i = self.predictor(t)
        didt = self.grad(i, t)[0]
        di2dt2 = self.grad(didt, t)[0]
        return di2dt2 + didt*self.solver.R/self.solver.L + i/(self.solver.L*self.solver.C)

    def grad(self, outputs, inputs):
        """Computes the partial derivative of
        an output with respect to an input."""
        return torch.autograd.grad(
            outputs,
            inputs,
            grad_outputs=torch.ones_like(outputs),
            create_graph=True
        )

    def make_predictions(self, t):
        t = torch.from_numpy(t).to(torch.float32).view(-1,1).to(self.device)
        self.predictor.eval()
        with torch.no_grad():
            return self.predictor(t).cpu().numpy()


class Training:

    def __init__(self, nn_solver, no_epochs, lr,
                 physics_loss=True, method='fd',
                 best_window=1000):

        self.nn_solver = nn_solver
        self.no_epochs = no_epochs
        self.datalossF = nn.MSELoss()
        self.physics_loss = physics_loss
        self.method = method.lower()
        self.best_window = best_window

        self.optimizer = torch.optim.Adam(
            self.nn_solver.predictor.parameters(), lr=lr
        )

        if self.method not in ['fd', 'autograd']:
            raise ValueError("Method must be 'fd' or 'autograd'")

        self.history = {
            'total': [],
            'data': [],
            'physics': []
        }

        self.training_time = None
        self.best_epoch = None
        self.best_loss = float('inf')

    def calculate_physics_loss(self):

        if self.method == 'fd':
            residual = self.nn_solver.f_nn0(
                self.nn_solver.collocation_points
            )
        else:
            residual = self.nn_solver.f_nn1(
                self.nn_solver.collocation_points
            )

        return residual.square().mean()

    def training_loop(self):

        start = time.perf_counter()

        best_weights = None

        for epoch in range(self.no_epochs):

            self.nn_solver.predictor.train()
            self.optimizer.zero_grad()

            physicsL = self.calculate_physics_loss()

            dataL = self.datalossF(
                self.nn_solver.predictor(
                    self.nn_solver.data_points *
                    self.nn_solver.solver.dt
                ),
                self.nn_solver.data_values
            )

            loss = dataL

            if self.physics_loss:
                loss += physicsL

            loss.backward()
            self.optimizer.step()

            total_loss = loss.item()

            self.history['total'].append(total_loss)
            self.history['data'].append(dataL.item())
            self.history['physics'].append(physicsL.item())

            # Find best model within the last best_window epochs
            window_start = max(0, epoch - self.best_window + 1)

            if epoch >= self.no_epochs - self.best_window:
                if total_loss < self.best_loss:
                    self.best_loss = total_loss
                    self.best_epoch = epoch
                    best_weights = copy.deepcopy(
                        self.nn_solver.predictor.state_dict()
                    )

            if epoch % 1000 == 0:
                print(
                    f"[{self.method}] Epoch [{epoch}/{self.no_epochs}] "
                    f"Data Loss: {dataL.item():.6e}, "
                    f"Physics Loss: {physicsL.item():.6e}"
                )

        # Restore best model
        if best_weights is not None:
            self.nn_solver.predictor.load_state_dict(best_weights)

        self.training_time = time.perf_counter() - start

        print(f"\n[{self.method}] Best epoch: {self.best_epoch}")
        print(f"[{self.method}] Best loss: {self.best_loss:.6e}")
        print(f"Training time: {self.training_time:.3f} s")

        return self.history


# ============================================================
# COMMON DATA
# ============================================================

data_points = np.array([0, 10, 50, 100, 200,
                        300, 400, 500, 700, 1000])

data_values = it[data_points]

no_collocation_points = 100

np.random.seed(42)

collocation_points = np.sort(
    np.random.uniform(1, no_timesteps + 1,
                      no_collocation_points)
)

# ============================================================
# CREATE TWO IDENTICAL NEURAL NETWORKS
# ============================================================

torch.manual_seed(42)

solver_nn_fd = NN_solver(
    predictor=build_mlp(),
    solver=solver,
    data=[data_points, data_values],
    collocation_points=collocation_points
)

torch.manual_seed(42)

solver_nn_ad = NN_solver(
    predictor=build_mlp(),
    solver=solver,
    data=[data_points, data_values],
    collocation_points=collocation_points
)

# ============================================================
# TRAINING
# ============================================================

no_epochs = 20000
learning_rate = 1.e-3

train_fd = Training(
    solver_nn_fd,
    no_epochs=20000,
    lr=1.e-3,
    physics_loss=True,
    method='fd',
    best_window=1000
)

train_ad = Training(
    solver_nn_ad,
    no_epochs=20000,
    lr=1.e-3,
    physics_loss=True,
    method='autograd',
    best_window=1000
)

# Train both models

train_fd.training_loop()
train_ad.training_loop()


# ============================================================
# PREDICTIONS
# ============================================================

t_eval = np.arange(len(it)) * solver.dt

pred_fd = solver_nn_fd.make_predictions(t_eval).flatten()
pred_ad = solver_nn_ad.make_predictions(t_eval).flatten()

reference = np.asarray(it).flatten()

# ============================================================
# PREDICTION ACCURACY
# ============================================================

mse_fd = np.mean((pred_fd - reference)**2)
mse_ad = np.mean((pred_ad - reference)**2)

print("\nPrediction accuracy:")
print(f"Finite differences MSE: {mse_fd:.6e}")
print(f"Autograd MSE:           {mse_ad:.6e}")

# ============================================================
# FINAL PHYSICS LOSS
# ============================================================

def evaluate_physics_loss(training):

    training.nn_solver.predictor.eval()

    with torch.enable_grad():
        loss = training.calculate_physics_loss()

    return loss.item()


physics_fd = evaluate_physics_loss(train_fd)
physics_ad = evaluate_physics_loss(train_ad)

print("\nFinal physics loss:")
print(f"Finite differences: {physics_fd:.6e}")
print(f"Autograd:           {physics_ad:.6e}")

# ============================================================
# TRAINING TIME
# ============================================================

time_fd = train_fd.training_time
time_ad = train_ad.training_time

print("\nTraining time:")
print(f"Finite differences: {time_fd:.3f} s")
print(f"Autograd:           {time_ad:.3f} s")


plt.figure(figsize=(11, 5))

plt.plot(t_eval, reference, 'k-', linewidth=2,
         label='Numerical solution')

plt.plot(t_eval, pred_fd, '--', linewidth=1.5,
         label='PINN - finite differences')

plt.plot(t_eval, pred_ad, ':', linewidth=2,
         label='PINN - autograd')

plt.scatter(data_points * solver.dt, data_values,
            color='red', zorder=5, label='Training data')

plt.xlabel('Time')
plt.ylabel('Current')
plt.title('PINN prediction comparison')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 5))

plt.plot(train_fd.history['total'],
         label='Finite differences')

plt.plot(train_ad.history['total'],
         label='Autograd')

plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('Total loss')
plt.title('Training loss')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(10, 5))

plt.plot(train_fd.history['physics'],
         label='Finite differences')

plt.plot(train_ad.history['physics'],
         label='Autograd')

plt.yscale('log')
plt.xlabel('Epoch')
plt.ylabel('Physics loss')
plt.title('Physics loss during training')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(7, 5))

plt.bar(
    ['Finite differences', 'Autograd'],
    [mse_fd, mse_ad]
)

plt.yscale('log')
plt.ylabel('MSE')
plt.title('Prediction accuracy')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


plt.figure(figsize=(7, 5))

plt.bar(
    ['Finite differences', 'Autograd'],
    [time_fd, time_ad]
)

plt.ylabel('Training time [s]')
plt.title('Computational cost')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()
