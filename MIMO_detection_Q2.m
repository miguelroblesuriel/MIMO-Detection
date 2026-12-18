clear; clc; close all;

load('mimo_detection.mat');

signal = Hc * sc;
noise_base = yc - signal;
SNR_original = 10 * log10(norm(signal)^2 / norm(noise_base)^2);

[M, N] = size(Hc);
n = 2 * N;
H = [real(Hc), -imag(Hc);
     imag(Hc),  real(Hc)];
Q = H' * H;

x_true = [sign(real(sc)); sign(imag(sc))];
sc_true = x_true(1:N) + 1j*x_true(N+1:end);

snr_list = [SNR_original, 16, 13, 10, 7, 4, 0, -10, -20, -30];
num_trials = 100;      % noise realizations per SNR
K_rand = 1000;         % Gaussian randomization samples
num_snr = numel(snr_list);

blue = [0.00 0.45 0.74];
orange = [0.90 0.60 0.00];

% Detection schemes (columns of the histories below)
names = {'Direct rounding', 'Gaussian randomization'};
num_met = numel(names);

sigma2_hist = zeros(num_snr, 1);
f_sdr_hist = zeros(num_snr, 1);
f_hist = zeros(num_snr, num_met);
gam_hist = zeros(num_snr, num_met);
ber_hist = zeros(num_snr, num_met);
ser_hist = zeros(num_snr, num_met);
t_hist = zeros(num_snr, 1);
cpu_hist = zeros(num_snr, 1);
it_hist = zeros(num_snr, 1);
valid_hist = zeros(num_snr, 1);

rng(0);

fprintf('Original SNR: %.2f dB | 60*N threshold on sigma^2: %.1f\n', SNR_original, 60*N);

for idx = 1:num_snr
    snr_val = snr_list(idx);
    sigma2 = norm(signal)^2 / (M * 10^(snr_val / 10));
    sigma2_hist(idx) = sigma2;

    for trial = 1:num_trials
        noise_k = sqrt(sigma2 / 2) * (randn(M, 1) + 1j * randn(M, 1));
        yc_k = signal + noise_k;
        y_k = [real(yc_k); imag(yc_k)];
        b_k = H' * y_k;
        c_k = y_k' * y_k;

        t_cpu = cputime;
        tic;
        cvx_begin sdp quiet
            cvx_solver sdpt3
            variable x_k(n)
            variable X_k(n,n) symmetric
            minimize(trace(Q * X_k) - 2 * b_k' * x_k + c_k)
            subject to
                diag(X_k) == ones(n, 1);
                [X_k, x_k; x_k', 1] >= 0;
        cvx_end
        elapsed_time = toc;
        cpu_time = cputime - t_cpu;

        % Skip trials where the solver failed
        if ~contains(cvx_status, 'Solved')
            warning('SNR %.2f dB, trial %d: %s', snr_val, trial, cvx_status);
            continue
        end

        f_sdr = cvx_optval;

        % Lifted matrix Z = [X, x; x', 1] (symmetrized)
        Z_k = 0.5 * ([X_k, x_k; x_k', 1] + [X_k, x_k; x_k', 1]');

        % 1) Direct (sign) rounding
        x_dir = 2 * (x_k >= 0) - 1;

        % 2) Gaussian randomization, xi ~ N(0, Z) (never worse than direct rounding)
        x_rand = gauss_rand(Z_k, H, y_k, x_dir, K_rand);

        X_det = [x_dir, x_rand];

        % Accumulate
        valid_hist(idx) = valid_hist(idx) + 1;
        f_sdr_hist(idx) = f_sdr_hist(idx) + f_sdr;
        for m = 1:num_met
            x_m = X_det(:, m);
            sc_m = x_m(1:N) + 1j * x_m(N+1:end);
            f_m = norm(y_k - H * x_m)^2;
            f_hist(idx, m) = f_hist(idx, m) + f_m;
            gam_hist(idx, m) = gam_hist(idx, m) + f_m / f_sdr;
            ber_hist(idx, m) = ber_hist(idx, m) + mean(x_m ~= x_true);
            ser_hist(idx, m) = ser_hist(idx, m) + mean(sc_m ~= sc_true);
        end
        t_hist(idx) = t_hist(idx) + elapsed_time;
        cpu_hist(idx) = cpu_hist(idx) + cpu_time;
        it_hist(idx) = it_hist(idx) + cvx_slvitr;
    end

    % Averages over the valid trials
    K = valid_hist(idx);
    f_sdr_hist(idx) = f_sdr_hist(idx) / K;
    f_hist(idx, :) = f_hist(idx, :) / K;
    gam_hist(idx, :) = gam_hist(idx, :) / K;
    ber_hist(idx, :) = ber_hist(idx, :) / K;
    ser_hist(idx, :) = ser_hist(idx, :) / K;
    t_hist(idx) = t_hist(idx) / K;
    cpu_hist(idx) = cpu_hist(idx) / K;
    it_hist(idx) = it_hist(idx) / K;
end

%% Results tables
fprintf('\nSDP SOLVER (CVX + SDPT3, interior point): average over valid trials\n');
fprintf('SNR(dB)   sigma^2     f_SDR       time(s)   CPU(s)    iter   valid\n');
for idx = 1:num_snr
    fprintf('%-9.2f %-11.4f %-11.4f %-9.4f %-9.4f %-6.1f %d\n', ...
        snr_list(idx), sigma2_hist(idx), f_sdr_hist(idx), t_hist(idx), cpu_hist(idx), it_hist(idx), valid_hist(idx));
end

fprintf('\nBER\n');
fprintf('SNR(dB)   %-16s %-24s\n', names{:});
for idx = 1:num_snr
    fprintf('%-9.2f %-16.4f %-24.4f\n', snr_list(idx), ber_hist(idx, :));
end

fprintf('\nSER\n');
fprintf('SNR(dB)   %-16s %-24s\n', names{:});
for idx = 1:num_snr
    fprintf('%-9.2f %-16.4f %-24.4f\n', snr_list(idx), ser_hist(idx, :));
end

fprintf('\nApproximation ratio gamma = f / f_SDR\n');
fprintf('SNR(dB)   %-16s %-24s\n', names{:});
for idx = 1:num_snr
    fprintf('%-9.2f %-16.4f %-24.4f\n', snr_list(idx), gam_hist(idx, :));
end

%% Figures
styles = {'-o', '-s'};
colors = {blue, orange};

figure
hold on
for m = 1:num_met
    plot(snr_list, ber_hist(:, m), styles{m}, 'Color', colors{m}, 'LineWidth', 1.5)
end
set(gca, 'XDir', 'reverse')
grid on
xlabel('SNR [dB]')
ylabel('BER')
title('QPSK BER vs. SNR')
legend(names, 'Location', 'best')

figure
hold on
for m = 1:num_met
    plot(snr_list, ser_hist(:, m), styles{m}, 'Color', colors{m}, 'LineWidth', 1.5)
end
set(gca, 'XDir', 'reverse')
grid on
xlabel('SNR [dB]')
ylabel('SER')
title('QPSK SER vs. SNR')
legend(names, 'Location', 'best')

% The 5.5 bound only applies when sigma^2 >= 60*N
bound = nan(num_snr, 1);
bound(sigma2_hist >= 60*N) = 5.5;

figure
hold on
for m = 1:num_met
    plot(snr_list, gam_hist(:, m), styles{m}, 'Color', colors{m}, 'LineWidth', 1.5)
end
plot(snr_list, bound, '--d', 'Color', 'k', 'LineWidth', 1.5)
plot(snr_list, ones(size(snr_list)), ':', 'Color', 'k', 'LineWidth', 1.5)
set(gca, 'XDir', 'reverse')
ylim([0.5, max([6.2; 1.05*gam_hist(:)])])
grid on
xlabel('SNR [dB]')
ylabel('\gamma = f / f_{SDR}')
title('Approximation ratio \gamma vs. SNR (QPSK)')
legend([names, {'Low-SNR bound (\gamma = 5.5)', 'Tight (\gamma = 1)'}], 'Location', 'best')

figure
hold on
plot(snr_list, t_hist, '-o', 'Color', blue, 'LineWidth', 1.5)
plot(snr_list, cpu_hist, '-s', 'Color', orange, 'LineWidth', 1.5)
set(gca, 'XDir', 'reverse')
grid on
xlabel('SNR [dB]')
ylabel('Time [s]')
title('CVX (SDPT3) computation time vs. SNR')
legend({'Elapsed', 'CPU'}, 'Location', 'best')

%% Local functions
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
    if f_min < norm(y - H * x0)^2
        x_best = S(:, i_min);
    else
        x_best = x0;
    end
end
