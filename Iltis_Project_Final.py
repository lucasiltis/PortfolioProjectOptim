import numpy as np
import matplotlib.pyplot as plt
import cvxpy as cp
import scipy.optimize as sp
import pandas as pd
import yfinance as yf
import time
from Supporting_functions import *
from scipy.linalg import sqrtm


### Each question is implemented in a function named question_i()
### To see the results of a question, call question_i() at the bottom of the file

### Question 1)

def question_1():

    # Adapted from the CVXPY documentation

    # Problem data.
    m = 30
    n = 20
    np.random.seed(1)
    A = np.random.randn(m, n)
    b = np.random.randn(m)

    # Construct the problem.
    x = cp.Variable(n)
    objective = cp.Minimize(0.5*cp.sum_squares(A @ x - b))
    constraints = [0 <= x, x <= 1]
    prob = cp.Problem(objective, constraints)

    # The optimal objective is returned by prob.solve().
    result = prob.solve()
    # The optimal value for x is stored in x.value.
    print("\nQuestion 1\n")
    print(x.value)
    # The optimal Lagrange multiplier for a constraint
    # is stored in constraint.dual_value.
    print(constraints[0].dual_value)
    print(prob.status, result)   #return the value of f(x*) : 9.9156


### Question 2)

def question_2():


    print("\nQuestion 2\n")

    n_list = np.arange(20, 201, 10)          # 20, 30, ..., 200
    m_list = (1.5 * n_list).astype(int)      # 30, 45, ..., 300
    n_rep = 5                                # repetitions per size (median)
    temps = []

    for n, m in zip(n_list, m_list):
        np.random.seed(1)
        A = np.random.randn(m, n)
        b = np.random.randn(m)
        x = cp.Variable(n)
        objective = cp.Minimize(0.5 * cp.sum_squares(A @ x - b))
        constraints = [0 <= x, x <= 1]
        prob = cp.Problem(objective, constraints)

        t_rep = []
        for _ in range(n_rep): #take the median of the time value on n_rep iterations
            t0 = time.perf_counter()
            prob.solve(solver=cp.CLARABEL)
            t_rep.append(time.perf_counter() - t0)
        temps.append(np.median(t_rep))
        #print(f'n = {n:3d}, m = {m:3d}, time = {1e3 * temps[-1]:7.2f} ms, f* = {prob.value:.4f}')

    temps = np.array(temps)

    # Solution found for the last (largest) size of the loop: n = 200, m = 300
    x_opt = np.clip(x.value, 0, 1)            # remove round-off values such as -1e-10
    print(f'\nSolution for n = {n}, m = {m}: status = {prob.status}, f(x*) = {prob.value:.4f}')
    print(f'components at 0: {np.sum(x_opt < 1e-6)}, at 1: {np.sum(x_opt > 1 - 1e-6)}, '
          f'interior: {np.sum((x_opt > 1e-6) & (x_opt < 1 - 1e-6))}')
    print('x* =', np.round(x_opt, 4))

    # Linear regression in log-log scale: time ~ C * n^p
    big = n_list >= 0       # fit on all sizes
    p, logC = np.polyfit(np.log(n_list[big]), np.log(temps[big]), 1)
    print(f'\nEmpirical growth: time ~ n^{p:.2f}')

    # Figure
    plt.figure(figsize=(6.3, 3.5))
    plt.loglog(n_list, 1e3 * temps, 'o', label='CVXPY (Clarabel), median of 5 runs')
    plt.loglog(n_list, 1e3 * np.exp(logC) * n_list**p, '--', label=fr'Fit $\propto n^{{{p:.2f}}}$')
    plt.xlabel(r'$n$ (with $m = 1.5\,n$)')
    plt.ylabel('Computational time [ms]')
    plt.grid(which='both', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('q2_time.pdf')
    plt.show()



### Question 3)

def question_3():

    print("\nQuestion 3\n")


    n_list = np.arange(20, 201, 10)          # same sizes as in Q2
    m_list = (1.5 * n_list).astype(int)
    n_rep = 5                                # repetitions per size (median)
    temps = []

    for n, m in zip(n_list, m_list):
        np.random.seed(1)
        A = np.random.randn(m, n)
        b = np.random.randn(m)

        f = lambda y: 0.5 * np.sum((A @ y - b)**2)        # cost
        grad = lambda y: A.T @ (A @ y - b)                 # exact gradient
        x0 = 0.5 * np.ones(n)
        bounds = [(0, 1)] * n                              # 0 <= y_i <= 1

        t_rep = []
        for _ in range(n_rep):
            t0 = time.perf_counter()
            res = sp.minimize(f, x0, jac=grad, method='SLSQP', bounds=bounds,
                              options={'ftol': 1e-12, 'maxiter': 1000})
            t_rep.append(time.perf_counter() - t0)
        temps.append(np.median(t_rep))
        #print(f'n = {n:3d}, m = {m:3d}, time = {1e3 * temps[-1]:7.2f} ms, 'f'{res.nit:3d} it., success = {res.success}, f* = {res.fun:.6f}')

    temps = np.array(temps)

    # Solution found for the last (largest) size: n = 200, m = 300
    x_opt = res.x
    print(f'\nSolution for n = {n}, m = {m}: f(x*) = {res.fun:.4f}')
    print(f'components at 0: {np.sum(x_opt < 1e-6)}, at 1: {np.sum(x_opt > 1 - 1e-6)}, '
          f'interior: {np.sum((x_opt > 1e-6) & (x_opt < 1 - 1e-6))}')

    # Linear regression in log-log scale: time ~ C * n^p
    big = n_list >= 60
    p, logC = np.polyfit(np.log(n_list[big]), np.log(temps[big]), 1)
    print(f'\nEmpirical growth: time ~ n^{p:.2f}')

    # Figure
    plt.figure(figsize=(6.3, 3.5))
    plt.loglog(n_list, 1e3 * temps, 's', color='C1', label='SLSQP (exact gradient), median of 5 runs')
    plt.loglog(n_list, 1e3 * np.exp(logC) * n_list**p, '--', color='C1', label=fr'Fit $\propto n^{{{p:.2f}}}$')
    plt.xticks([20, 50, 100, 200], ['20', '50', '100', '200'])
    plt.minorticks_off()
    plt.xlabel(r'$n$ (with $m = 1.5\,n$)')
    plt.ylabel('Computational time [ms]')
    plt.grid(which='both', alpha=0.4)
    plt.legend()
    plt.tight_layout()
    plt.savefig('q3_time.pdf')
    plt.show()

    ## CVXPY solve the problem in ~O(n^2) and SLQSP in ~O(n^3)



### Question 4)

## Patched download_finance_data function for pandas 3 >=

def download_finance_data(n_assets=10):
    """Provided function, with two changes (see README.md):
    - qq[ii] replaced by qq.iloc[ii] (positional indexing, required by pandas >= 3);
    - tickers updated: MMC renamed MRSH, SEE removed (delisted)."""

    # Date range
    start = '2016-01-01'
    end = '2019-12-30'

    # Tickers of assets (updated w.r.t. the provided list):
    # - MMC (Marsh McLennan) trades as MRSH since January 2026: Yahoo Finance only knows the new symbol
    # - SEE (Sealed Air) was taken private and delisted in April 2026: no data available any more
    assets = ['JCI', 'TGT', 'CMCSA', 'CPB', 'MO', 'MRSH', 'JPM',
              'ZION', 'PSA', 'BAX', 'BMY', 'LUV', 'PCAR', 'TXT', 'TMO',
              'MSFT', 'HPQ', 'VZ', 'CNP', 'NI', 'T', 'BA']
    assets.sort()

    # Downloading data
    if n_assets > len(assets):
        print(f'Warning: max number of assets is limited to {len(assets)}')
        n_assets = len(assets)

    # Training
    training_data = yf.download(assets[:n_assets], start=start, end=end, group_by="ticker", progress=False)

    # Testing
    testing_data = yf.download(assets[:n_assets], start='2020-01-01', end='2020-12-30', group_by="ticker", progress=False)

    Y = dict()
    # Compute the daily returns (in %):
    for ast in assets[:n_assets]:
        qq = training_data[ast]['Close']
        Y[ast] = [100 * (qq.iloc[ii] - qq.iloc[ii - 1]) / qq.iloc[ii - 1] for ii in range(1, len(qq))]

    training_df = pd.DataFrame(data=Y)

    Y = dict()
    # Compute the daily returns (in %):
    for ast in assets[:n_assets]:
        qq = testing_data[ast]['Close']
        Y[ast] = [100 * (qq.iloc[ii] - qq.iloc[ii - 1]) / qq.iloc[ii - 1] for ii in range(1, len(qq))]

    testing_df = pd.DataFrame(data=Y)

    # Clear error message if a ticker can no longer be downloaded (renamed or delisted)
    failed = [a for a in training_df.columns if training_df[a].isna().all() or testing_df[a].isna().all()]
    if failed:
        raise RuntimeError(f'No data downloaded for {failed}: ticker renamed or delisted?')

    return training_df, testing_df

# Minimal expected daily return [%]: 1.7 % per year (Livret A rate since August 2026, risk-free rate) 
R_MIN = 1.7 / 252


def markovitz_portfolio(mu, sigma, r_min=R_MIN):
    """Solve the Markowitz problem (1) with CVXPY:
           min_x  x^T Sigma x   s.t.  mu^T x >= r_min,  1^T x = 1,  x >= 0.
    Returns the optimal weights as an (n, 1) array (the shape expected by compute_metrics)."""
    n = sigma.shape[0]
    x = cp.Variable(n)
    objective = cp.Minimize(cp.quad_form(x, cp.psd_wrap(sigma)))   # sigma is PSD (covariance matrix)
    constraints = [mu.ravel() @ x >= r_min, cp.sum(x) == 1, x >= 0]
    prob = cp.Problem(objective, constraints)
    prob.solve(solver=cp.CLARABEL)
    if prob.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        raise ValueError(f'Markowitz problem {prob.status}: no portfolio reaches r_min = {r_min:.4f} %')
    x_opt = np.maximum(x.value, 0)          # remove round-off values such as -1e-10
    return (x_opt / x_opt.sum()).reshape(-1, 1)


def question_4():

    print("\nQuestion 4\n")

    Ytrain, Ytest = download_finance_data(n_assets=3)
    mu, sigma = compute_moments(Ytrain)
    x = markovitz_portfolio(mu, sigma)

    print(f'Training set: {Ytrain.shape[0]} days, test set: {Ytest.shape[0]} days, assets: {list(Ytrain.columns)}')
    print('\nmu (mean daily return, %) =', np.round(mu.ravel(), 4))
    print('\nsigma (covariance of daily returns, %^2) =\n', np.round(sigma, 4))

    print('\nOptimal weights x* =', np.round(x.ravel(), 4))
    print(f'sum(x*) = {x.sum():.6f}')
    ret = (mu @ x).item()
    var = (x.T @ sigma @ x).item()
    print(f'Expected daily return mu^T x* = {ret:.4f} %  (r_min = {R_MIN:.4f} %): '
          f'return constraint {"active" if ret - R_MIN < 1e-6 else "inactive"}')
    print(f'Daily variance x*^T Sigma x* = {var:.4f} %^2, annualised std = {np.sqrt(252 * var):.2f} %')
    return x



### Question 5)

def question_5():

    print("\nQuestion 5\n")

    n_max = 20
    Ytrain_all, Ytest_all = download_finance_data(n_assets=n_max)   # downloaded once
    n_values = np.arange(3, n_max + 1)                                # 3, 4, ..., 20
    ret_tr, std_tr, ret_te, std_te, n_active = [], [], [], [], []

    for n in n_values:
        # Tickers are sorted: the first n columns = download_finance_data(n_assets=n)
        Ytrain, Ytest = Ytrain_all.iloc[:, :n], Ytest_all.iloc[:, :n]
        mu, sigma = compute_moments(Ytrain)
        x = markovitz_portfolio(mu, sigma)

        print(f'\n----- n = {n} assets -----')
        s_tr, s_te = compute_metrics(x, Ytrain, Ytest)

        ret_tr.append(s_tr.iloc[0, 0])
        std_tr.append(s_tr.iloc[1, 0])
        ret_te.append(s_te.iloc[0, 0])
        std_te.append(s_te.iloc[1, 0])
        n_active.append(int(np.sum(x > 1e-3)))      # assets with a weight above 0.1 %

    # Summary table
    summary = pd.DataFrame({'n': n_values, 'Return train': ret_tr, 'Std train': std_tr,
                            'Return test': ret_te, 'Std test': std_te, 'Assets used': n_active})
    print('\nAnnualised return and std. dev. [%] of the Markowitz portfolio:')
    print(summary.round(2).to_string(index=False))

    # Figure 1: annualised std. dev. and return vs number of assets
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.8))
    ax[0].plot(n_values, std_tr, 'o-', label='Training (2016-2019)')
    ax[0].plot(n_values, std_te, 's-', label='Test (2020)')
    ax[0].set_ylabel('Annualised std. dev. [%]')
    ax[0].set_title('(a) Risk')
    ax[1].plot(n_values, ret_tr, 'o-', label='Training (2016-2019)')
    ax[1].plot(n_values, ret_te, 's-', label='Test (2020)')
    ax[1].axhline(0, color='black', linewidth=0.8)
    ax[1].set_ylabel('Annualised return [%]')
    ax[1].set_title('(b) Return')
    for a in ax:
        a.set_xlabel('Number of assets $n$')
        a.grid(alpha=0.4)
        a.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig('q5_metrics_vs_n.pdf')
    plt.show()

    # Figure 2: optimal weights for n = 20 (bar chart: the pie chart needs riskfolio-lib)
    plt.figure(figsize=(6.3, 2.8))
    plt.bar(Ytrain_all.columns, 100 * x.ravel())
    plt.ylabel('Weight [%]')
    plt.title(f'Optimal weights, n = {n_max} assets')
    plt.xticks(rotation=90)
    plt.grid(axis='y', alpha=0.4)
    plt.tight_layout()
    plt.savefig('q5_weights.pdf')
    plt.show()





### Question 6)

def question_6():

    print("\nQuestion 6\n")

    ### See the report 


### Question 7)

def sqp_solver(A, b, x0, k_max=100, tol=1e-6):
    """SQP for  min 1/2 ||Ax - b||^2  s.t.  0 <= x <= 1,  ||x||^2 >= 1/2.

    At each iteration k, the convex subproblem (6) is solved with CVXPY:
    - the cost is quadratic, so its second-order Taylor model is exact,
    - the nonconvex constraint c(x) = 1/2 - ||x||^2 <= 0 is linearised like in (6):
    c(x^k) - 2 <x^k, dx> <= 0,
    - the box constraints are affine and kept as they are.
    The subproblem is declared once with parameters (x^k, c(x^k)): only their values change.
    Returns the last iterate and the history of the relevant quantities."""
    n = A.shape[1]
    xk = cp.Parameter(n)           # current iterate x^k
    ck = cp.Parameter()            # constraint value c(x^k) = 1/2 - ||x^k||^2
    dx = cp.Variable(n)            # step
    subproblem = cp.Problem(cp.Minimize(0.5 * cp.sum_squares(A @ (xk + dx) - b)),
                            [ck - 2 * (xk @ dx) <= 0, xk + dx >= 0, xk + dx <= 1])

    f = lambda x: 0.5 * np.sum((A @ x - b)**2)
    x = x0.copy()
    hist = {'f': [f(x)], 'residual': [np.linalg.norm(A @ x - b)], 'norm2': [x @ x], 'step': []}
    for k in range(k_max):
        xk.value = x
        ck.value = 0.5 - x @ x
        subproblem.solve(solver=cp.CLARABEL)
        if subproblem.status != cp.OPTIMAL:
            print(f'  iteration {k}: subproblem {subproblem.status}, stop')
            break
        x = np.clip(x + dx.value, 0, 1)        # remove round-off values outside [0, 1]
        hist['f'].append(f(x))
        hist['residual'].append(np.linalg.norm(A @ x - b))
        hist['norm2'].append(x @ x)
        hist['step'].append(np.linalg.norm(dx.value))
        if hist['step'][-1] <= tol:            # dx = 0  <=>  x^k is a KKT point of (7)
            break
    return x, hist

def question_7():

    print("\nQuestion 7\n")

    

    n, m = 20, 30
    np.random.seed(1)
    A = np.random.randn(m, n)
    b = np.random.randn(m)

    # Solution of Q1 (box constraints only): it violates ||x||^2 >= 1/2, so it is an infeasible start
    y = cp.Variable(n)
    cp.Problem(cp.Minimize(0.5 * cp.sum_squares(A @ y - b)), [y >= 0, y <= 1]).solve(solver=cp.CLARABEL)

    # Initial points: (name for the terminal, label for the figure, x0)
    rs = np.random.RandomState(0)
    starts = [('0.5 * ones', r'$x^0 = 0.5\,\mathbf{1}$', 0.5 * np.ones(n)),
              ('uniform #1', r'$x^0 \sim \mathcal{U}([0,1]^n)$ #1', rs.rand(n)),
              ('uniform #2', r'$x^0 \sim \mathcal{U}([0,1]^n)$ #2', rs.rand(n)),
              ('0.1 * ones (infeasible)', r'$x^0 = 0.1\,\mathbf{1}$ (infeasible)', 0.1 * np.ones(n)),
              ('Q1 solution (infeasible)', r'$x^0$ = solution of Q1 (infeasible)', y.value.copy())]

    results = []
    for name, label, x0 in starts:
        x, h = sqp_solver(A, b, x0)
        results.append((label, x, h))
        print(f'{name:25s}: {len(h["step"]):2d} iterations, f(x*) = {h["f"][-1]:.6f}, '
              f'||x*||^2 - 1/2 = {x @ x - 0.5:+.1e}, min(x*) = {x.min():.1e}, max(x*) = {x.max():.4f}')

    f_best = min(h['f'][-1] for _, _, h in results)
    x_best = min(results, key=lambda r: r[2]['f'][-1])[1]
    print(f'\nBest cost: {f_best:.8f}; max distance between the final points: '
          f'{max(np.linalg.norm(x - x_best) for _, x, _ in results):.1e}')

    # Figure: (a) cost, (b) step length, (c) nonconvex constraint, along the iterations
    fig, ax = plt.subplots(1, 3, figsize=(6.3, 2.9))
    markers = ['o', 's', '^', 'D', 'v']
    for (label, x, h), mk in zip(results, markers):
        ax[0].semilogy(np.abs(np.array(h['f']) - f_best) / f_best, marker=mk, label=label)
        ax[1].semilogy(np.arange(1, len(h['step']) + 1), h['step'], marker=mk)
        ax[2].plot(np.array(h['norm2']) - 0.5, marker=mk)
    ax[0].set_ylabel(r'$|f(x^k) - f_{\mathrm{best}}| \,/\, f_{\mathrm{best}}$')
    ax[0].set_title('(a) Cost')
    ax[1].set_ylabel(r'$\|\delta x^k\|_2$')
    ax[1].set_title('(b) Step length')
    ax[2].axhline(0, color='black', linewidth=0.8)
    ax[2].set_yscale('symlog', linthresh=1e-2)
    ax[2].set_ylabel(r'$\|x^k\|_2^2 - 1/2$')
    ax[2].set_title('(c) Constraint')
    for a in ax:
        a.set_xlabel('Iteration $k$')
        a.xaxis.set_major_locator(plt.MaxNLocator(integer=True))
        a.grid(alpha=0.4)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.16, 1, 1))
    plt.savefig('q7_sqp.pdf')
    plt.show()




### Question 8)

def slsqp_solver(A, b, x0):
    """Same problem (7) with scipy.optimize: SLSQP, exact gradients of the cost and of the constraint."""
    n = A.shape[1]
    f = lambda x: 0.5 * np.sum((A @ x - b)**2)
    grad = lambda x: A.T @ (A @ x - b)
    constraint = {'type': 'ineq', 'fun': lambda x: x @ x - 0.5, 'jac': lambda x: 2 * x}   # ||x||^2 - 1/2 >= 0
    return sp.minimize(f, x0, jac=grad, method='SLSQP', bounds=[(0, 1)] * n,
                    constraints=[constraint], options={'ftol': 1e-12, 'maxiter': 500})


def question_8():

    print("\nQuestion 8\n")

    n, m = 20, 30
    np.random.seed(1)
    A = np.random.randn(m, n)
    b = np.random.randn(m)
    f = lambda x: 0.5 * np.sum((A @ x - b)**2)
    n_rep=5

    # Same initial points as in Question 7
    y = cp.Variable(n)
    cp.Problem(cp.Minimize(0.5 * cp.sum_squares(A @ y - b)), [y >= 0, y <= 1]).solve(solver=cp.CLARABEL)
    rs = np.random.RandomState(0)
    starts = [('0.5 * ones', 0.5 * np.ones(n)), ('uniform #1', rs.rand(n)), ('uniform #2', rs.rand(n)),
            ('0.1 * ones (infeasible)', 0.1 * np.ones(n)), ('Q1 solution (infeasible)', y.value.copy())]

    rows = []
    for name, x0 in starts:
        t_sqp, t_slsqp = [], []
        for _ in range(n_rep):                       # median time over n_rep runs
            t0 = time.perf_counter()
            x_sqp, h = sqp_solver(A, b, x0)
            t_sqp.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            res = slsqp_solver(A, b, x0)
            t_slsqp.append(time.perf_counter() - t0)
        for method, x, nit, t in [('SQP + CVXPY', x_sqp, len(h['step']), t_sqp),
                                ('SLSQP', res.x, res.nit, t_slsqp)]:
            rows.append({'start': name, 'method': method, 'time [ms]': 1e3 * np.median(t),
                        'iterations': nit, 'cost f(x*)': f(x), '||x*||^2 - 1/2': x @ x - 0.5,
                        'box violation': max(0.0, -x.min(), x.max() - 1)})
        print(f'{name:25s}: ||x_SQP - x_SLSQP|| = {np.linalg.norm(x_sqp - res.x):.1e}, SLSQP success = {res.success}')

    table = pd.DataFrame(rows)
    print()
    print(table.to_string(index=False, float_format='{:.4g}'.format,
                        formatters={'cost f(x*)': '{:.8f}'.format}))
    print('\nMedian over the initial points:')
    print(table.groupby('method')[['time [ms]', 'iterations']].median().round(2))






### Question 9)

def kurtosis_coefficients(Ytrain):
    """Coefficients of Problem (4): L2 and the square root of S2 Sigma4 S2^T (provided functions)."""
    n = Ytrain.shape[1]
    D2, L2, S4 = compute_coefficients(Ytrain, n)
    S2 = D2.T @ D2 @ L2
    Sigma_4_sqrt = np.real(sqrtm(S2 @ S4 @ S2.T))       # sqrtm may return tiny imaginary parts
    return L2, 0.5 * (Sigma_4_sqrt + Sigma_4_sqrt.T)    # symmetrise the round-off errors


def kurtosis_value(x, L2, Sigma_4_sqrt):
    """Value of Problem (4) at a portfolio x: g(x) = ||[S2 Sigma4 S2^T]^{1/2} L2 vec(x x^T)||_2,
    i.e. the square root of the fourth central moment of the daily portfolio return."""
    return np.linalg.norm(Sigma_4_sqrt @ (L2 @ np.outer(x, x).reshape(-1)))


def kurtosis_reference(Ytrain, mu, r_min=R_MIN):
    """Certified global minimiser, used only to assess the SCP. Since g(x)^2 = mean(((r_t - r_mean)^T x)^4),
    minimising g is equivalent to the CONVEX problem  min ||R x||_4  under the constraints of Problem (1)."""
    R = (Ytrain - Ytrain.mean()).to_numpy()              # centred daily returns
    x = cp.Variable(R.shape[1])
    cp.Problem(cp.Minimize(cp.pnorm(R @ x, 4)), [cp.sum(x) == 1, x >= 0, mu.ravel() @ x >= r_min]
               ).solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
    return np.maximum(x.value, 0)


def kurtosis_scp_solve(L2, Sigma_4_sqrt, mu, x0, r_min=R_MIN, k_max=100, tol=1e-7, as_printed=False):
    """SCP for Problem (4) based on the perturbation problems (8), solved with CVXPY.

    Two changes with respect to (8) as printed in the subject (as_printed=True keeps them, to show the issue):
      - X = x x^T is linearised symmetrically: X^k + dX = x^k x^k^T + x^k dx^T + dx x^k^T,
      - the constraint X^k + dX >= 0 (PSD) is removed.
    With 2 x^k dx^T or with the PSD constraint, every feasible dx is parallel to x^k, hence dx = 0
    as soon as 1^T x^k = 1: the iterates never move.
    All the variables are updated additively (x = x^k + alpha dx, X = X^k + alpha dX, ...); the step
    alpha = 1 is halved if the true cost does not decrease enough (safeguard, almost never used)."""
    n = len(x0)
    p = n * (n + 1) // 2
    # Parameters: current iterate (x^k, X^k, z^k, g^k) and the product x^k x^k^T
    xk = cp.Parameter(n)
    Xk = cp.Parameter((n, n), symmetric=True)
    xxk = cp.Parameter((n, n), symmetric=True)
    zk = cp.Parameter((p, 1))
    gk = cp.Parameter()
    # Perturbations
    dx = cp.Variable(n)
    dX = cp.Variable((n, n), symmetric=True)
    dz = cp.Variable((p, 1))
    dg = cp.Variable()

    if as_printed:
        linearisation = xxk + 2 * cp.outer(xk, dx)
    else:
        linearisation = xxk + cp.outer(xk, dx) + cp.outer(dx, xk)
    constraints = [Xk + dX == linearisation,
                   zk + dz == L2 @ cp.reshape(cp.vec(Xk + dX, order='F'), (n * n, 1), order='F'),
                   cp.SOC(gk + dg, Sigma_4_sqrt @ (zk + dz)),
                   cp.sum(xk + dx) == 1,
                   xk + dx >= 0,
                   mu.ravel() @ (xk + dx) >= r_min]
    if as_printed:
        constraints.append(Xk + dX >> 0)
    subproblem = cp.Problem(cp.Minimize(gk + dg), constraints)

    g_true = lambda v: kurtosis_value(v, L2, Sigma_4_sqrt)
    x, X = x0.copy(), np.outer(x0, x0)
    z, g = L2 @ X.reshape(-1, 1), g_true(x0)
    hist = {'g': [g_true(x)], 'step': []}
    t0 = time.perf_counter()
    for k in range(k_max):
        xk.value, Xk.value, xxk.value, zk.value, gk.value = x, X, np.outer(x, x), z, g
        subproblem.solve(solver=cp.CLARABEL, tol_gap_abs=1e-9, tol_gap_rel=1e-9, tol_feas=1e-9)
        if subproblem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
            print(f'  iteration {k}: subproblem {subproblem.status}, stop')
            break
        predicted_decrease = g_true(x) - subproblem.value
        if tol > 0 and predicted_decrease <= 1e-12 * g_true(x):
            break                                   # no predicted decrease: x^k is stationary
        alpha = 1.0                                 # safeguard: backtracking on the true cost
        while g_true(x + alpha * dx.value) > g_true(x) - 1e-4 * alpha * predicted_decrease and alpha > 1e-3:
            alpha /= 2
        x = x + alpha * dx.value
        X = X + alpha * dX.value
        z = z + alpha * dz.value
        g = g + alpha * dg.value
        hist['g'].append(g_true(x))
        hist['step'].append(alpha * np.linalg.norm(dx.value))
        if hist['step'][-1] <= tol:
            break
    hist['time'] = time.perf_counter() - t0
    return x, hist


def portfolio_statistics(x, Y):
    """Annualised return and std. dev. [%], fourth-moment root m4^(1/4) [% per day], kurtosis m4 / sigma^4."""
    r = Y.to_numpy() @ x.ravel()                     # daily returns of the portfolio [%]
    c = r - r.mean()
    m2, m4 = np.mean(c**2), np.mean(c**4)
    return {'Return [%/yr]': 252 * r.mean(), 'Std [%/yr]': np.sqrt(252 * np.var(r, ddof=1)),
            'm4^(1/4) [%/day]': m4**0.25, 'Kurtosis': m4 / m2**2}


def question_9():

    print("\nQuestion 9\n")

    n = 20
    Ytrain, Ytest = download_finance_data(n_assets=n)
    mu, sigma = compute_moments(Ytrain)
    L2, Sigma_4_sqrt = kurtosis_coefficients(Ytrain)
    g = lambda v: kurtosis_value(v, L2, Sigma_4_sqrt)

    x_mv = markovitz_portfolio(mu, sigma).ravel()           # minimum-variance portfolio (Q4)
    x_ref = kurtosis_reference(Ytrain, mu)                   # certified global minimiser
    g_star = g(x_ref)
    print(f'Reference optimal value (convex reformulation): g* = {g_star:.8f}')

    # Initial points (all feasible)
    rs = np.random.RandomState(1)
    starts = [('Equal weights', np.ones(n) / n),
              ('Min.-variance portfolio', x_mv),
              ('Asset of largest mean', np.eye(n)[np.argmax(mu)]),
              ('Random (Dirichlet) #1', rs.dirichlet(np.ones(n))),
              ('Random (Dirichlet) #2', rs.dirichlet(0.2 * np.ones(n)))]

    results = []
    for name, x0 in starts:
        x, h = kurtosis_scp_solve(L2, Sigma_4_sqrt, mu, x0)
        results.append((name, x, h))
        print(f'{name:24s}: mu^T x0 - r_min = {mu.ravel() @ x0 - R_MIN:+.4f}, {len(h["step"]):2d} iterations, '
              f'{h["time"]:.2f} s, (g - g*)/g* = {(g(x) - g_star) / g_star:+.1e}, '
              f'||x - x*||_1 = {np.sum(np.abs(x - x_ref)):.1e}')

    # Perturbation problems (8) as printed in the subject: the iterates do not move
    _, h_printed = kurtosis_scp_solve(L2, Sigma_4_sqrt, mu, np.ones(n) / n, k_max=15, tol=0.0, as_printed=True)
    print(f'\n(8) as printed, from equal weights: max ||dx|| over 15 iterations = {max(h_printed["step"]):.1e}')

    # Figure 1: convergence of the SCP
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.1))
    markers = ['o', 's', '^', 'D', 'v']
    for (name, x, h), mk in zip(results, markers):
        ax[0].semilogy(np.abs(np.array(h['g']) - g_star) / g_star, marker=mk, markevery=3, label=name)
        ax[1].semilogy(np.arange(1, len(h['step']) + 1), h['step'], marker=mk, markevery=3)
    ax[0].semilogy(np.abs(np.array(h_printed['g']) - g_star) / g_star, 'k--', label='(8) as printed')
    ax[0].set_ylabel(r'$|g(x^k) - g^\star| \,/\, g^\star$')
    ax[0].set_title('(a) Optimality gap')
    ax[1].set_ylabel(r'$\|\delta x^k\|_2$')
    ax[1].set_title('(b) Step length')
    for a in ax:
        a.set_xlabel('Iteration $k$')
        a.grid(alpha=0.4)
    handles, labels = ax[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=8, frameon=False)
    plt.tight_layout(rect=(0, 0.14, 1, 1))
    plt.savefig('q9_scp_convergence.pdf')
    plt.show()

    # Comparison with the minimum-variance portfolio, on the training and test sets
    x_mk = results[0][1]                                    # minimum-kurtosis portfolio (SCP)
    stats = []
    for label, x in [('Min. variance', x_mv), ('Min. kurtosis', x_mk)]:
        for period, Y in [('2016-2019', Ytrain), ('2020', Ytest)]:
            stats.append({'Portfolio': label, 'Period': period, **portfolio_statistics(x, Y)})
    print('\nMinimum-variance vs minimum-kurtosis portfolio:')
    print(pd.DataFrame(stats).round(3).to_string(index=False))

    # Figure 2: optimal weights and distribution of the daily returns in 2020
    fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.0), gridspec_kw={'width_ratios': [1.4, 1]})
    pos = np.arange(n)
    ax[0].bar(pos - 0.2, 100 * x_mv, width=0.4, label='Min. variance')
    ax[0].bar(pos + 0.2, 100 * x_mk, width=0.4, label='Min. kurtosis')
    ax[0].set_xticks(pos, Ytrain.columns, rotation=90, fontsize=8)
    ax[0].set_ylabel('Weight [%]')
    ax[0].set_title('(a) Optimal weights')
    ax[0].grid(axis='y', alpha=0.4)
    ax[0].legend(fontsize=8)
    returns = {'Min. variance': Ytest.to_numpy() @ x_mv, 'Min. kurtosis': Ytest.to_numpy() @ x_mk}
    bins = np.linspace(min(r.min() for r in returns.values()), max(r.max() for r in returns.values()), 40)
    for lab, r in returns.items():
        ax[1].hist(r, bins=bins, density=True, histtype='step', linewidth=1.5, label=lab)
    ax[1].set_yscale('log')
    ax[1].set_xlabel('Daily return in 2020 [%]')
    ax[1].set_ylabel('Density (log scale)')
    ax[1].set_title('(b) Returns in 2020')
    ax[1].grid(alpha=0.4)
    ax[1].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig('q9_kurtosis_vs_variance.pdf')
    plt.show()


### Question 10)


def kurtosis_slsqp_solve(L2, Sigma_4_sqrt, mu, x0, r_min=R_MIN, lifted=True):
    """Problem (4) with scipy.optimize and SLSQP, with exact gradients.

    lifted=True : unknowns w = (x, z, g), as in Problem (4). X is eliminated: since z = L2 vec(X)
                  collects the entries of the symmetric matrix X, the nonconvex constraint X = x x^T
                  becomes z = L2 vec(x x^T).
    lifted=False: z and g are eliminated too, i.e. min_x g(x) under the constraints of Problem (1).
    """
    n = len(x0)
    p = n * (n + 1) // 2
    M = Sigma_4_sqrt.T @ Sigma_4_sqrt
    mu = mu.ravel()
    s = lambda x: L2 @ np.outer(x, x).reshape(-1)                          # L2 vec(x x^T)
    jac_s = lambda x: L2 @ (np.kron(x[:, None], np.eye(n)) + np.kron(np.eye(n), x[:, None]))

    if lifted:
        w0 = np.concatenate([x0, s(x0), [kurtosis_value(x0, L2, Sigma_4_sqrt)]])
        cost = lambda w: w[-1]                                            # minimise g
        cost_grad = lambda w: np.eye(n + p + 1)[-1]
        cone = lambda w: np.linalg.norm(Sigma_4_sqrt @ w[n:n + p])        # ||Sigma_4^(1/2) z||
        constraints = [
            {'type': 'eq', 'fun': lambda w: w[n:n + p] - s(w[:n]),         # z = L2 vec(x x^T)
             'jac': lambda w: np.hstack([-jac_s(w[:n]), np.eye(p), np.zeros((p, 1))])},
            {'type': 'eq', 'fun': lambda w: np.sum(w[:n]) - 1,
             'jac': lambda w: np.concatenate([np.ones(n), np.zeros(p + 1)])},
            {'type': 'ineq', 'fun': lambda w: w[-1] - cone(w),            # SOC: ||...|| <= g
             'jac': lambda w: np.concatenate([np.zeros(n), -M @ w[n:n + p] / cone(w), [1.0]])},
            {'type': 'ineq', 'fun': lambda w: mu @ w[:n] - r_min,
             'jac': lambda w: np.concatenate([mu, np.zeros(p + 1)])}]
        bounds = [(0, 1)] * n + [(None, None)] * (p + 1)
    else:
        w0 = x0.copy()
        cost = lambda x: np.sqrt(s(x) @ M @ s(x))                         # g(x)
        cost_grad = lambda x: jac_s(x).T @ (M @ s(x)) / cost(x)
        constraints = [{'type': 'eq', 'fun': lambda x: np.sum(x) - 1, 'jac': lambda x: np.ones(n)},
                       {'type': 'ineq', 'fun': lambda x: mu @ x - r_min, 'jac': lambda x: mu}]
        bounds = [(0, 1)] * n

    t0 = time.perf_counter()
    res = sp.minimize(cost, w0, jac=cost_grad, method='SLSQP', bounds=bounds, constraints=constraints,
                      options={'ftol': 1e-12, 'maxiter': 1000})
    return res.x[:n], {'time': time.perf_counter() - t0, 'iterations': res.nit, 'success': res.success}


def question_10():

    print("\nQuestion 10\n")

    n = 20
    Ytrain, Ytest = download_finance_data(n_assets=n)
    mu, sigma = compute_moments(Ytrain)
    L2, Sigma_4_sqrt = kurtosis_coefficients(Ytrain)
    g = lambda v: kurtosis_value(v, L2, Sigma_4_sqrt)

    x_ref = kurtosis_reference(Ytrain, mu)                   # certified global minimiser
    g_star = g(x_ref)
    x_mv = markovitz_portfolio(mu, sigma).ravel()
    print(f'Reference optimal value (convex reformulation): g* = {g_star:.8f}\n')

    # Same initial points as in Question 9
    rs = np.random.RandomState(1)
    starts = [('Equal weights', np.ones(n) / n),
              ('Min.-variance portfolio', x_mv),
              ('Asset of largest mean', np.eye(n)[np.argmax(mu)]),
              ('Random (Dirichlet) #1', rs.dirichlet(np.ones(n))),
              ('Random (Dirichlet) #2', rs.dirichlet(0.2 * np.ones(n)))]

    rows = []
    for name, x0 in starts:
        x_scp, h = kurtosis_scp_solve(L2, Sigma_4_sqrt, mu, x0)
        h['iterations'] = len(h['step'])
        runs = [('SCP + CVXPY (Q9)', x_scp, h),
                ('SLSQP on (4)', *kurtosis_slsqp_solve(L2, Sigma_4_sqrt, mu, x0, lifted=True)),
                ('SLSQP, x only', *kurtosis_slsqp_solve(L2, Sigma_4_sqrt, mu, x0, lifted=False))]
        for method, x, info in runs:
            violation = max(abs(np.sum(x) - 1), -np.min(x), R_MIN - mu.ravel() @ x, 0)
            rows.append({'Start': name, 'Method': method,
                         'Time [ms]': 1e3 * info['time'],
                         'Iterations': info['iterations'],
                         '(g - g*)/g*': (g(x) - g_star) / g_star,
                         '||x - x*||_1': np.sum(np.abs(x - x_ref)),
                         'Max. violation': violation})
    df = pd.DataFrame(rows)
    fmt = {'Time [ms]': '{:.1f}'.format, 'Iterations': '{:.0f}'.format, '(g - g*)/g*': '{:+.1e}'.format,
           '||x - x*||_1': '{:.1e}'.format, 'Max. violation': '{:.1e}'.format}
    print(df.to_string(index=False, formatters=fmt))
    print('\nMedian over the 5 initial points:')
    print(df.drop(columns='Start').groupby('Method', sort=False).median().to_string(formatters=fmt))


#main

question_1()
question_2()
question_3()
question_4()
question_5()
question_6()
question_7()
question_8()
question_9()
question_10()


