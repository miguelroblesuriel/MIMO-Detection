clear; clc; close all;

load('mimo_detection.mat');

signal = Hc * sc;
noise_base = yc - signal;
SNR_original = 10 * log10(norm(signal)^2 / norm(noise_base)^2);

[M, N] = size(Hc);
n = 2 * N;
p = n + 1;
H = [real(Hc), -imag(Hc);
     imag(Hc),  real(Hc)];
y = [real(yc); imag(yc)];
C = build_C(H, y);          % homogenized cost: trace(C*Z) = ||y - H*x||^2 for Z = [x;1][x;1]'

x_true = [sign(real(sc)); sign(imag(sc))];

snr_list = [SNR_original, 16, 13, 10, 7, 4, 0, -10, -20, -30];
num_trials = 20;       % noise realizations per SNR (PGD + CVX per trial is costly)
K_rand = 1000;         % Gaussian randomization samples
num_snr = numel(snr_list);

% PGD options (optimal values from the parameter search: eta = 50, J = 1;
% K = 1500 leaves margin over the ~1000 iterations needed to converge)
opt = struct('alpha_factor', 50, 'beta', 1, 'max_iter', 1500, 'max_proj', 1, ...
             'tol_PGD', 1e-6, 'tol_proj', 1e-5);

blue = [0.00 0.45 0.74];
orange = [0.90 0.60 0.00];
green = [0.47 0.67 0.19];

% Detection schemes: first 2 from CVX, last 2 from PGD
met_names = {'Direct rounding', 'Gaussian randomization'};
names = [strcat('CVX: ', met_names), strcat('PGD: ', met_names)];
num_met = numel(names);

rng(0);

%% Warm-up (avoids counting solver start-up in the timings)
opt_warm = opt;
opt_warm.max_iter = 5;
solve_cvx(C);
solve_pgd(C, opt_warm, eye(p));

%% Original dataset: CVX vs. PGD
[Z_cvx, f_cvx, info_cvx] = solve_cvx(C);
assert(info_cvx.ok, 'CVX status: %s', info_cvx.status);
[Z_pgd, info_pgd] = solve_pgd(C, opt, Z_cvx);
k = info_pgd.iter;
h = info_pgd.h;
gap = max(h(:, 1) - f_cvx, eps);

D = [detect_all(Z_cvx, H, y, x_true, N, K_rand);
     detect_all(Z_pgd, H, y, x_true, N, K_rand)];

%% Monte Carlo over noise realizations
ber = nan(num_snr, num_trials, num_met);
ser = nan(num_snr, num_trials, num_met);
gap_mc = nan(num_snr, num_trials);
t_mc = nan(num_snr, num_trials, 2);       % [CVX, PGD]
it_mc = nan(num_snr, num_trials, 2);      % [CVX, PGD]

for trial = 1:num_trials
    fprintf('Monte Carlo trial %d/%d\n', trial, num_trials);
    for idx = 1:num_snr
        snr_val = snr_list(idx);
        sigma2 = norm(signal)^2 / (M * 10^(snr_val / 10));
        noise_k = sqrt(sigma2 / 2) * (randn(M, 1) + 1j * randn(M, 1));
        yc_k = signal + noise_k;
        y_k = [real(yc_k); imag(yc_k)];
        C_k = build_C(H, y_k);

        [Z_c, f_c, info_c] = solve_cvx(C_k);

        % Skip trials where the solver failed
        if ~info_c.ok
            warning('SNR %.2f dB, trial %d: %s', snr_val, trial, info_c.status);
            continue
        end

        [Z_p, info_p] = solve_pgd(C_k, opt, Z_c);
        D_k = [detect_all(Z_c, H, y_k, x_true, N, K_rand);
               detect_all(Z_p, H, y_k, x_true, N, K_rand)];

        ber(idx, trial, :) = D_k(:, 1);
        ser(idx, trial, :) = D_k(:, 2);
        gap_mc(idx, trial) = (info_p.f - f_c) / abs(f_c);
        t_mc(idx, trial, :) = [info_c.time, info_p.time];
        it_mc(idx, trial, :) = [info_c.iter, info_p.iter];
    end
end

% Averages over the valid trials
ber_avg = squeeze(mean(ber, 2, 'omitnan'));
ser_avg = squeeze(mean(ser, 2, 'omitnan'));
gap_avg = mean(gap_mc, 2, 'omitnan');
t_avg = squeeze(mean(t_mc, 2, 'omitnan'));
it_avg = squeeze(mean(it_mc, 2, 'omitnan'));
valid = sum(~isnan(gap_mc), 2);

%% Results
fprintf('\n===== PGD VS CVX (SNR = %.2f dB) =====\n', SNR_original);
fprintf('Converged: %d after %d iterations (CVX: %d)\n', info_pgd.converged, k, info_cvx.iter);
fprintf('Objective: PGD %.6f | CVX %.6f | relative gap %.2e\n', info_pgd.f, f_cvx, (info_pgd.f - f_cvx) / abs(f_cvx));
fprintf('Distance to the CVX solution: %.2e\n', norm(Z_pgd - Z_cvx, 'fro'));
fprintf('Elapsed time: PGD %.4f s | CVX %.4f s\n', info_pgd.time, info_cvx.time);
fprintf('CPU time: PGD %.4f s | CVX %.4f s\n', info_pgd.cpu, info_cvx.cpu);
fprintf('Eig decompositions: %d\n', info_pgd.total_eig);
fprintf('Diagonal error: %.2e | Min eigenvalue: %.2e | Projection error: %.2e | Last step: %.2e\n', ...
    norm(diag(Z_pgd) - 1), min(eig(Z_pgd)), info_pgd.proj_error, h(end, 2));

fprintf('\nDETECTION QUALITY [original dataset]\n');
disp(array2table(D, 'VariableNames', {'BER', 'SER', 'Cost'}, 'RowNames', names));

fprintf('\n===== %d MONTE CARLO TRIALS =====\n', num_trials);
var_names = [{'SNR'}, matlab.lang.makeValidName(names)];
fprintf('\nBER\n');
disp(array2table([snr_list(:), ber_avg], 'VariableNames', var_names));
fprintf('SER\n');
disp(array2table([snr_list(:), ser_avg], 'VariableNames', var_names));
fprintf('PGD VS CVX: GAP, TIME [s] AND ITERATIONS\n');
disp(array2table([snr_list(:), gap_avg, t_avg, it_avg, valid], ...
    'VariableNames', {'SNR', 'rel_gap', 't_CVX', 't_PGD', 'it_CVX', 'it_PGD', 'valid'}));

%% Figures
figure
tiledlayout(2, 2)
xs = {1:k, h(:, 5), 1:k, 1:k};
ys = {gap, gap, max(h(:, 3), eps), max(h(:, 4), eps)};
cols = {blue, blue, orange, green};
xl = {'Iteration', 'Elapsed time [s]', 'Iteration', 'Iteration'};
yl = {'Objective gap relative to CVX', 'Objective gap relative to CVX', 'Projection error', '||Z_k - Z_{CVX}||_F'};
tt = {'PGD convergence', 'PGD gap vs. time (dashed: CVX total time)', 'Projection error', 'Distance to the CVX solution'};
for q = 1:4
    nexttile
    semilogy(xs{q}, ys{q}, 'Color', cols{q}, 'LineWidth', 1.5)
    if q == 2
        hold on
        plot(info_cvx.time * [1 1], ylim, '--k', 'LineWidth', 1.5)
        legend({'PGD', 'CVX'}, 'Location', 'best')
    end
    grid on
    xlabel(xl{q})
    ylabel(yl{q})
    title(tt{q})
end

% Blue: CVX, orange: PGD
styles = {'-o', '--s'};
labels = {'BER', 'SER'};
metrics = {ber_avg, ser_avg};

figure
tiledlayout(2, 2)
for q = 1:2
    nexttile
    hold on
    for m = 1:2
        plot(snr_list, metrics{q}(:, m), styles{m}, 'Color', blue, 'LineWidth', 1.5)
    end
    for m = 1:2
        plot(snr_list, metrics{q}(:, 2 + m), styles{m}, 'Color', orange, 'LineWidth', 1.5)
    end
    set(gca, 'XDir', 'reverse')
    grid on
    xlabel('SNR [dB]')
    ylabel(labels{q})
    title(['QPSK ' labels{q} ' vs. SNR'])
    if q == 1
        legend(names, 'Location', 'best')
    end
end
nexttile
semilogy(snr_list, max(gap_avg, eps), '-o', 'Color', green, 'LineWidth', 1.5)
set(gca, 'XDir', 'reverse')
grid on
xlabel('SNR [dB]')
ylabel('Relative objective gap')
title('PGD accuracy vs. SNR')
nexttile
plot(snr_list, t_avg(:, 1), '-o', 'Color', blue, 'LineWidth', 1.5)
hold on
plot(snr_list, t_avg(:, 2), '-s', 'Color', orange, 'LineWidth', 1.5)
set(gca, 'XDir', 'reverse')
grid on
xlabel('SNR [dB]')
ylabel('Elapsed time [s]')
title('Computation time vs. SNR')
legend({'CVX (SDPT3)', 'PGD'}, 'Location', 'best')

%% Local functions
function C = build_C(H, y)
    C = [H'*H, -H'*y; -y'*H, y'*y];
end

function [Z, f, info] = solve_cvx(C)
    p = size(C, 1);
    t_cpu = cputime;
    tic;
    cvx_begin sdp quiet
        cvx_solver sdpt3
        variable Z(p,p) symmetric
        minimize(trace(C * Z))
        subject to
            diag(Z) == ones(p, 1);
            Z >= 0;
    cvx_end
    info = struct('time', toc, 'cpu', cputime - t_cpu, 'iter', cvx_slvitr, ...
                  'status', cvx_status, 'ok', contains(cvx_status, 'Solved'));
    f = cvx_optval;
end

function [Z, info] = solve_pgd(C, o, Z_ref)
    % Projected gradient descent on {Z >= 0, diag(Z) = 1}.
    % The projection is computed approximately (dual ascent on the diagonal
    % constraint, o.max_proj inner iterations) and feasibility is restored
    % by the rescaling Z = P ./ (d*d').
    p = size(C, 1);
    C0 = C - diag(diag(C));                % diag(Z) = 1, so the diagonal of C is a constant
    alpha = o.alpha_factor / norm(C0, 2);
    Z = eye(p);
    nu = zeros(p, 1);
    h = zeros(o.max_iter, 5);              % [objective, step, proj. error, dist. to ref, time]
    total_eig = 0;
    converged = false;
    perr = inf;
    t_cpu = cputime;
    timer = tic;
    for k = 1:o.max_iter
        Y = Z - alpha * C0;                % gradient step
        for j = 1:o.max_proj               % approximate projection
            R = Y - diag(nu);
            [V, Dm] = eig((R + R') / 2);
            P = V * diag(max(diag(Dm), 0)) * V';
            g = diag(P) - 1;
            perr = norm(g);
            if perr < o.tol_proj
                break;
            end
            nu = nu + o.beta * g;
        end
        total_eig = total_eig + j;
        P = P + 1e-12 * eye(p) * any(diag(P) <= 0);
        d = sqrt(diag(P));
        Zn = P ./ (d * d');                % restore diag(Z) = 1
        Zn = (Zn + Zn') / 2;
        step = norm(Zn - Z, 'fro');
        h(k, :) = [sum(sum(C .* Zn)), step, perr, norm(Zn - Z_ref, 'fro'), toc(timer)];
        Z = Zn;
        if step < o.tol_PGD && perr < o.tol_proj
            converged = true;
            break;
        end
    end
    info = struct('time', toc(timer), 'cpu', cputime - t_cpu, 'iter', k, 'converged', converged, ...
                  'total_eig', total_eig, 'proj_error', perr, 'f', sum(sum(C .* Z)), 'h', h(1:k, :));
end

function x_best = gauss_rand(Z, H, y, x0, K)
    % Gaussian randomization: xi ~ N(0, Z), s = sign(xi(1:n) * xi(n+1))
    n = size(H, 2);
    [V, D] = eig((Z + Z') / 2);
    L = V * sqrt(max(D, 0));
    Xi = L * randn(n + 1, K);
    S = sign(Xi(1:n, :) .* Xi(n+1, :));
    S(S == 0) = 1;
    f = sum((y - H * S).^2, 1);
    [f_min, i_min] = min(f);
    if f_min < norm(y - H * x0)^2         % never worse than direct rounding
        x_best = S(:, i_min);
    else
        x_best = x0;
    end
end

function out = detect_all(Z, H, y, x_true, N, K_rand)
    % Rows: direct rounding, randomization
    % Cols: BER, SER, cost ||y - H*x||^2
    x_dir = 2 * (Z(1:end-1, end) >= 0) - 1;
    x_rnd = gauss_rand(Z, H, y, x_dir, K_rand);
    X = {x_dir, x_rnd};
    cplx = @(v) v(1:N) + 1j * v(N+1:end);
    out = zeros(2, 3);
    for i = 1:2
        out(i, :) = [mean(X{i} ~= x_true), mean(cplx(X{i}) ~= cplx(x_true)), norm(y - H * X{i})^2];
    end
end
