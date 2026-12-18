clear; clc; close all;

% Grid search over the PGD parameters (alpha = eta/||C0||_2, J = inner projection
% iterations, K = outer iteration limit) and over the SNR, to find the most efficient
% configuration and see how the optimum depends on the noise level.
%
% Criterion: computational cost (number of eigendecompositions) needed to bring the
% objective within gap_target of the CVX optimum, averaged over several problem
% instances. Configurations that do not reach the target within eig_budget are
% penalized. K is not a grid dimension: the PGD trajectory is deterministic, so the
% iteration at which the target is reached is the K that this configuration needs.

load('mimo_detection.mat');

signal = Hc * sc;
noise_base = yc - signal;
SNR_original = 10 * log10(norm(signal)^2 / norm(noise_base)^2);

[M, N] = size(Hc);
n = 2 * N;
p = n + 1;
H = [real(Hc), -imag(Hc);
     imag(Hc),  real(Hc)];

% ----------------------- Search settings -----------------------
eta_values = [25 50 100 200 400];    % step size factor: alpha = eta / ||C0||_2
J_values = [1 2 3 5 10];             % inner projection iterations
snr_list = [SNR_original, 16, 12, 8, 4, 0];   % SNR values to compare [dB]
beta = 1;                            % dual step size
tol_proj = 1e-5;                     % inner projection tolerance
eig_budget = 2000;                   % max eigendecompositions per run
gap_target = 1e-4;                   % target relative objective gap w.r.t. CVX
num_inst = 3;                        % instances per SNR (first one at SNR_original = original data)
eig_penalty = 2 * eig_budget;        % cost assigned when the target is not reached

num_eta = numel(eta_values);
num_J = numel(J_values);
num_snr = numel(snr_list);

blue = [0.00 0.45 0.74];
orange = [0.90 0.60 0.00];
green = [0.47 0.67 0.19];

rng(0);

%% Problem instances and CVX references
C_inst = cell(num_snr, num_inst);
f_cvx = zeros(num_snr, num_inst);
for s = 1:num_snr
    for i = 1:num_inst
        if s == 1 && i == 1
            y_i = [real(yc); imag(yc)];
        else
            sigma2 = norm(signal)^2 / (M * 10^(snr_list(s) / 10));
            yc_i = signal + sqrt(sigma2 / 2) * (randn(M, 1) + 1j * randn(M, 1));
            y_i = [real(yc_i); imag(yc_i)];
        end
        C_inst{s, i} = [H'*H, -H'*y_i; -y_i'*H, y_i'*y_i];
        [~, f_cvx(s, i), ok] = solve_cvx(C_inst{s, i});
        assert(ok, 'CVX failed (SNR %.2f dB, instance %d)', snr_list(s), i);
        fprintf('CVX reference: SNR %.2f dB, instance %d/%d (f = %.5f)\n', snr_list(s), i, num_inst, f_cvx(s, i));
    end
end

%% Grid search
eig_t = nan(num_eta, num_J, num_snr, num_inst);    % eigendecompositions to reach the target
iter_t = nan(num_eta, num_J, num_snr, num_inst);   % outer iterations to reach the target
time_t = nan(num_eta, num_J, num_snr, num_inst);   % elapsed time to reach the target [s]
gap_end = nan(num_eta, num_J, num_snr, num_inst);  % final gap after eig_budget
H1 = cell(num_eta, num_J);                         % histories on the original dataset (for plotting)

for ia = 1:num_eta
    for ij = 1:num_J
        fprintf('eta = %g, J = %d\n', eta_values(ia), J_values(ij));
        for s = 1:num_snr
            for i = 1:num_inst
                h = run_pgd(C_inst{s, i}, eta_values(ia), J_values(ij), beta, eig_budget, tol_proj);
                gap = max((h(:, 1) - f_cvx(s, i)) / abs(f_cvx(s, i)), eps);
                idx = find(gap <= gap_target, 1);
                if isempty(idx)
                    eig_t(ia, ij, s, i) = eig_penalty;
                else
                    eig_t(ia, ij, s, i) = h(idx, 2);
                    iter_t(ia, ij, s, i) = idx;
                    time_t(ia, ij, s, i) = h(idx, 3);
                end
                gap_end(ia, ij, s, i) = gap(end);
                if s == 1 && i == 1
                    H1{ia, ij} = [gap, h(:, 2)];
                end
            end
        end
    end
end

%% Per-SNR scores (average over the instances of each SNR)
score_snr = mean(eig_t, 4);                       % [eta x J x SNR]
gap_snr = 10.^mean(log10(gap_end), 4);            % geometric mean of the final gap
iter_max_snr = max(iter_t, [], 4, 'omitnan');

%% Overall scores (average over all SNR values and instances)
score = mean(score_snr, 3);
reached = mean(mean(~isnan(iter_t), 4), 3);       % fraction of instances reaching the target
iter_mean = mean(mean(iter_t, 4, 'omitnan'), 3, 'omitnan');
iter_max = max(max(iter_t, [], 4, 'omitnan'), [], 3, 'omitnan');
time_mean = mean(mean(time_t, 4, 'omitnan'), 3, 'omitnan');
gap_geo = 10.^mean(mean(log10(gap_end), 4), 3);

[EE, JJ] = ndgrid(eta_values, J_values);
T = table(EE(:), JJ(:), score(:), reached(:), iter_mean(:), iter_max(:), time_mean(:), gap_geo(:), ...
    'VariableNames', {'eta', 'J', 'eig_to_target', 'reached', 'iter_mean', 'iter_max', 'time_s', 'final_gap'});
[T_sorted, order] = sortrows(T, {'eig_to_target', 'final_gap'});

fprintf('\n===== PGD PARAMETER SEARCH (all SNR values) =====\n');
fprintf('%d SNR values x %d instances | target gap %.0e | budget %d eigendecompositions\n', ...
    num_snr, num_inst, gap_target, eig_budget);
fprintf('(unreached targets are counted as %d eigendecompositions)\n\n', eig_penalty);
disp(T_sorted);

best = T_sorted(1, :);
fprintf('OVERALL OPTIMUM: eta = %g, J = %d  ->  %.0f eigendecompositions, %.1f outer iterations on average (max %d), gap after budget %.2e\n', ...
    best.eta, best.J, best.eig_to_target, best.iter_mean, best.iter_max, best.final_gap);
fprintf('Suggested iteration limit: K = %d (max over all instances that reached the target)\n', best.iter_max);

%% Best configuration for each SNR
R = zeros(num_snr, 6);
for s = 1:num_snr
    Ts = table(EE(:), JJ(:), reshape(score_snr(:, :, s), [], 1), reshape(gap_snr(:, :, s), [], 1), ...
        reshape(iter_max_snr(:, :, s), [], 1), 'VariableNames', {'eta', 'J', 'eig', 'gap', 'iter_max'});
    Ts = sortrows(Ts, {'eig', 'gap'});
    R(s, :) = [snr_list(s), Ts.eta(1), Ts.J(1), Ts.eig(1), Ts.iter_max(1), Ts.gap(1)];
end
fprintf('\nBEST CONFIGURATION PER SNR\n');
disp(array2table(R, 'VariableNames', {'SNR', 'eta', 'J', 'eig_to_target', 'iter_max', 'final_gap'}));

%% Figures
figure
tiledlayout(2, 2)

nexttile
imagesc(score)
heat_axes(eta_values, J_values)
title('Eigendecompositions to reach the target (all SNR)')
colorbar

nexttile
imagesc(log10(gap_geo))
heat_axes(eta_values, J_values)
title(sprintf('log_{10} gap after %d eigendecompositions', eig_budget))
colorbar

top = order(1:min(3, numel(order)));
line_colors = {blue, orange, green};

nexttile
hold on
for t = 1:numel(top)
    [ia, ij] = ind2sub([num_eta, num_J], top(t));
    semilogy(H1{ia, ij}(:, 2), H1{ia, ij}(:, 1), 'Color', line_colors{t}, 'LineWidth', 1.5, ...
        'DisplayName', sprintf('\\eta = %g, J = %d', eta_values(ia), J_values(ij)))
end
plot([0 eig_budget], gap_target * [1 1], ':k', 'LineWidth', 1.5, 'DisplayName', 'Target gap')
set(gca, 'YScale', 'log')
grid on
xlabel('Number of eigendecompositions')
ylabel('Objective gap relative to CVX')
title('Three best configurations (original dataset)')
legend('Location', 'best')

nexttile
hold on
for t = 1:numel(top)
    [ia, ij] = ind2sub([num_eta, num_J], top(t));
    plot(snr_list, squeeze(score_snr(ia, ij, :)), '-o', 'Color', line_colors{t}, 'LineWidth', 1.5, ...
        'DisplayName', sprintf('\\eta = %g, J = %d', eta_values(ia), J_values(ij)))
end
set(gca, 'XDir', 'reverse')
grid on
xlabel('SNR [dB]')
ylabel('Eigendecompositions to reach the target')
title('Cost vs. SNR (three best configurations)')
legend('Location', 'best')

%% Local functions
function heat_axes(eta_values, J_values)
    set(gca, 'XTick', 1:numel(J_values), 'XTickLabel', J_values, ...
             'YTick', 1:numel(eta_values), 'YTickLabel', eta_values, 'YDir', 'normal')
    xlabel('J (inner iterations)')
    ylabel('\eta (step size factor)')
end

function [Z, f, ok] = solve_cvx(C)
    p = size(C, 1);
    cvx_begin sdp quiet
        cvx_solver sdpt3
        variable Z(p,p) symmetric
        minimize(trace(C * Z))
        subject to
            diag(Z) == ones(p, 1);
            Z >= 0;
    cvx_end
    f = cvx_optval;
    ok = contains(cvx_status, 'Solved');
end

function h = run_pgd(C, eta, J, beta, eig_budget, tol_proj)
    % PGD with approximate projection (J dual-ascent steps + diagonal rescaling).
    % h(k,:) = [objective, cumulative eigendecompositions, elapsed time] per outer iteration.
    % Stops when the eigendecomposition budget is used up.
    p = size(C, 1);
    C0 = C - diag(diag(C));
    alpha = eta / norm(C0, 2);
    Z = eye(p);
    nu = zeros(p, 1);
    h = zeros(eig_budget, 3);
    cum_eig = 0;
    timer = tic;
    for k = 1:eig_budget
        Y = Z - alpha * C0;
        for j = 1:J
            R = Y - diag(nu);
            [V, Dm] = eig((R + R') / 2);
            P = V * diag(max(diag(Dm), 0)) * V';
            g = diag(P) - 1;
            cum_eig = cum_eig + 1;
            if norm(g) < tol_proj
                break;
            end
            nu = nu + beta * g;
        end
        P = P + 1e-12 * eye(p) * any(diag(P) <= 0);
        d = sqrt(diag(P));
        Z = P ./ (d * d');
        Z = (Z + Z') / 2;
        h(k, :) = [sum(sum(C .* Z)), cum_eig, toc(timer)];
        if cum_eig >= eig_budget
            break;
        end
    end
    h = h(1:k, :);
end
