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
% K = 1500 iterations to compare against CVX beyond the 1e-4 target accuracy)
opt = struct('alpha_factor', 50, 'beta', 1, 'max_iter', 1500, 'max_proj', 1, ...
             'tol_PGD', 1e-6, 'tol_proj', 1e-5, 'snap', []);

blue = [0.00 0.45 0.74];
orange = [0.90 0.60 0.00];
green = [0.47 0.67 0.19];

% Detection schemes (Gaussian randomization only): CVX and PGD
names = {'CVX: Gaussian randomization', 'PGD: Gaussian randomization'};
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
     detect_all(Z_pgd, H, y, x_true, N, K_rand)];   % rows: CVX, PGD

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
    plot(snr_list, metrics{q}(:, 1), styles{1}, 'Color', blue, 'LineWidth', 1.5)
    plot(snr_list, metrics{q}(:, 2), styles{2}, 'Color', orange, 'LineWidth', 1.5)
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

%% BER vs. SNR: effect of the number of PGD iterations K (LMMSE, PGD K = 25/100/400, CVX-SDR)
% Symbols come only from Gaussian randomization (K_rand samples, no direct
% rounding and no fallback to it). K is the number of PGD iterations: the PGD
% trajectory is deterministic, so a single run of max(K_list) iterations gives
% the iterates Z_K for every K in K_list.
snr_ber = 0:2:20;
K_list = [25 100 400];          % PGD iterations
K_rand_ber = 1000;              % randomization samples (same for PGD and CVX-SDR)
num_trials_ber = 50;            % noise realizations per SNR (increase for smoother curves at low BER)
run_cvx = true;                 % set to false to skip the CVX-SDR curve

opt_K = opt;
opt_K.max_iter = max(K_list);
opt_K.snap = K_list;
Es = mean(abs(sc).^2);          % average symbol energy (LMMSE regularization)
num_ber = numel(snr_ber);
ber_lmmse = zeros(num_ber, num_trials_ber);
ber_pgd_k = zeros(num_ber, num_trials_ber, numel(K_list));
ber_cvx_k = nan(num_ber, num_trials_ber);

rng(0);
for trial = 1:num_trials_ber
    fprintf('BER vs SNR: trial %d/%d\n', trial, num_trials_ber);
    for idx = 1:num_ber
        sigma2 = norm(signal)^2 / (M * 10^(snr_ber(idx) / 10));
        yc_k = signal + sqrt(sigma2 / 2) * (randn(M, 1) + 1j * randn(M, 1));
        y_k = [real(yc_k); imag(yc_k)];
        C_k = build_C(H, y_k);

        % LMMSE
        s_l = (Hc' * Hc + (sigma2 / Es) * eye(N)) \ (Hc' * yc_k);
        x_l = [sign(real(s_l)); sign(imag(s_l))];
        x_l(x_l == 0) = 1;
        ber_lmmse(idx, trial) = mean(x_l ~= x_true);

        % PGD stopped after K iterations + Gaussian randomization
        [~, info_p] = solve_pgd(C_k, opt_K, eye(p));
        for q = 1:numel(K_list)
            x_k = gauss_rand(info_p.Zs{q}, H, y_k, K_rand_ber);
            ber_pgd_k(idx, trial, q) = mean(x_k ~= x_true);
        end

        % CVX-SDR + Gaussian randomization
        if run_cvx
            [Z_c, ~, info_c] = solve_cvx(C_k);
            if info_c.ok
                x_c = gauss_rand(Z_c, H, y_k, K_rand_ber);
                ber_cvx_k(idx, trial) = mean(x_c ~= x_true);
            end
        end
    end
end

ber_lmmse_avg = mean(ber_lmmse, 2);
ber_pgd_k_avg = squeeze(mean(ber_pgd_k, 2));
ber_cvx_k_avg = mean(ber_cvx_k, 2, 'omitnan');

nz = @(v) max(v, 0) ./ (v > 0);   % 0 -> NaN (zeros cannot be drawn on a log axis)
c_red = [0.85 0.33 0.10];
c_yellow = [0.93 0.69 0.13];
c_purple = [0.49 0.18 0.56];
cols_pgd = {c_red, c_yellow, c_purple};

figure
semilogy(snr_ber, nz(ber_lmmse_avg), '--s', 'Color', blue, 'LineWidth', 1.5, 'MarkerSize', 7)
hold on
for q = 1:numel(K_list)
    semilogy(snr_ber, nz(ber_pgd_k_avg(:, q)), '-o', 'Color', cols_pgd{q}, 'LineWidth', 1.5, 'MarkerSize', 7)
end
leg = [{'LMMSE'}, arrayfun(@(K) sprintf('PGD, K = %d it.', K), K_list, 'UniformOutput', false)];
if run_cvx
    semilogy(snr_ber, nz(ber_cvx_k_avg), '-d', 'Color', green, 'LineWidth', 1.5, 'MarkerSize', 7)
    leg{end+1} = 'CVX-SDR';
end
grid on
xlabel('SNR (dB)')
ylabel('Bit Error Rate')
title('Detection performance')
legend(leg, 'Location', 'southwest')
xlim([0 20])

%% Local functions
function [S, f] = gauss_samples(Z, H, y, K)
    % Gaussian randomization: xi ~ N(0, Z), s = sign(xi(1:n) * xi(n+1))
    % Returns the K candidates (columns of S) and their costs ||y - H*s||^2
    n = size(H, 2);
    [V, D] = eig((Z + Z') / 2);
    L = V * sqrt(max(D, 0));
    Xi = L * randn(n + 1, K);
    S = sign(Xi(1:n, :) .* Xi(n+1, :));
    S(S == 0) = 1;
    f = sum((y - H * S).^2, 1);
end

function x_best = gauss_rand(Z, H, y, K)
    % Candidate with minimum ML cost among K Gaussian randomization samples
    [S, f] = gauss_samples(Z, H, y, K);
    [~, i_min] = min(f);
    x_best = S(:, i_min);
end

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
    Zs = cell(1, numel(o.snap));           % iterates at the iterations listed in o.snap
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
        Zs(o.snap == k) = {Z};
        if step < o.tol_PGD && perr < o.tol_proj
            converged = true;
            break;
        end
    end
    Zs(cellfun(@isempty, Zs)) = {Z};       % converged before reaching some snapshot
    info = struct('time', toc(timer), 'cpu', cputime - t_cpu, 'iter', k, 'converged', converged, ...
                  'total_eig', total_eig, 'proj_error', perr, 'f', sum(sum(C .* Z)), 'h', h(1:k, :), 'Zs', {Zs});
end

function out = detect_all(Z, H, y, x_true, N, K_rand)
    % Gaussian randomization. Out = [BER, SER, cost ||y - H*x||^2]
    x = gauss_rand(Z, H, y, K_rand);
    cplx = @(v) v(1:N) + 1j * v(N+1:end);
    out = [mean(x ~= x_true), mean(cplx(x) ~= cplx(x_true)), norm(y - H * x)^2];
end
