clear; clc; close all;
load hw8-part4.mat
rng(2)
k = 5;
L = 100;

[imp_res_1, s_hat_1] = single_deconv(x1, k, L);
[imp_res_2, s_hat_2] = single_deconv(x2, k, L);

figure
subplot(3, 1, 1)
plot(x1)
title('Observation')
subplot(3, 1, 2)
plot(s_hat_1)
title('Estimated spike signal')
subplot(3, 1, 3)
stem(imp_res_1)
title('Estimated impulse response')

figure
subplot(3, 1, 1)
plot(x2)
title('Observation')
subplot(3, 1, 2)
plot(s_hat_2)
title('Estimated spike signal')
subplot(3, 1, 3)
stem(imp_res_2)
title('Estimated impulse response')


[imp_res_1, s_hat] = multi_deconv(X, k, L);

figure
subplot(2, 1, 1)
plot(X(1, :))
title('X_1')
subplot(2, 1, 2)
plot(X(2, :))
title('X_2')
figure
subplot(4, 1, 1)
plot(s_hat(1, :))
title('Estimated spike signal')
subplot(4, 1, 2)
stem(imp_res_1(1, :))
title('Estimated impulse response')
subplot(4, 1, 3)
plot(s_hat(2, :))
title('Estimated spike signal')
subplot(4, 1, 4)
stem(imp_res_1(2, :))
title('Estimated impulse response')

function [imp_res, s_hat] = multi_deconv(X, k, L)
    channels = size(X, 1);
    A = randn(2, 2);
    A = A ./ vecnorm(A);
    for iter = 1:50
        B_hat = pinv(A) * X;
        for i = 1:channels
            [imp_res(i, :), s_hat(i, :)] = single_deconv(B_hat(i, :), k , L);
            B_hat(i, :) =  conv(imp_res(i, :), s_hat(i, :), 'same');
        end
        A = X * pinv(B_hat);
        A = A ./ vecnorm(A);
    end
end

function [imp_res, s_hat] = single_deconv(x, k, L)
    T = size(x, 2);
    imp_res_taus = round(linspace(1, T-L, k));
    imp_res_alpha = abs(randn(k, 1));
    for iter = 1:50
        y = x(imp_res_taus + (0:L-1)');
        s_hat = y * imp_res_alpha;
        s_hat = s_hat / norm(s_hat, 'fro');
        
        cor = conv(x, flip(s_hat), 'valid');
        for i = 1:k
            [imp_res_alpha(i), imp_res_taus(i)] = max(cor);
            cor(max(1, imp_res_taus(i) - L) : min(length(cor), imp_res_taus(i) + L)) = 0;
        end
    end
    
    imp_res = zeros(T, 1);
    imp_res(imp_res_taus) = imp_res_alpha;
end
