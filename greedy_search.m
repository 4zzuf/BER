function [W_LRA_MMSE_g, B_g, MSE_1] = greedy_search(B_all, alpha, n_cols, I_nr_r, Cn_r, H_r, Cx_r)
%GREEDY_SEARCH Greedy comparator selection for LRA-MMSE detection.
%   [W_LRA_MMSE_g, B_g, MSE_1] = GREEDY_SEARCH(B_all, alpha, n_cols,
%   I_nr_r, Cn_r, H_r, Cx_r) selects ALPHA comparator rows from B_ALL and
%   builds the corresponding LRA-MMSE filter. B_ALL is expected to contain
%   candidate comparator rows. The routine appends the identity matrix to
%   the selected rows, computes the resulting MMSE weights and returns the
%   achieved MSE.
%
%   This implementation ensures the candidate rows have the correct
%   orientation before concatenation with I_NR_R in order to avoid dimension
%   mismatch errors such as:
%       Error using vertcat
%       Dimensions of arrays being concatenated are not consistent.
%
%   Parameters
%   ----------
%   B_all  : matrix or collection of candidate comparator rows. If the
%            candidates are stored column-wise (size(B_all,2) == n_cols),
%            the routine transposes it so that each candidate becomes a
%            row vector.
%   alpha  : number of comparators to greedily select.
%   n_cols : number of columns of each comparator row (typically 2*Nr).
%   I_nr_r : identity matrix of size n_cols representing direct connections.
%   Cn_r   : noise covariance matrix in the real-valued representation.
%   H_r    : real-valued channel matrix.
%   Cx_r   : transmit covariance matrix in the real-valued representation.
%
%   Returns
%   -------
%   W_LRA_MMSE_g : LRA-MMSE weight matrix for the selected network.
%   B_g          : comparator network including the identity rows.
%   MSE_1        : mean squared error obtained for the final selection.

    % Ensure each candidate comparator is stored as a row vector
    if size(B_all, 2) ~= n_cols
        B_all = B_all.';
    end

    % Greedy selection of comparator rows
    remaining = 1:size(B_all, 1);
    B_g = I_nr_r;
    W_LRA_MMSE_g = [];
    MSE_1 = Inf;

    for iter = 1:alpha
        best_mse = Inf;
        best_idx = -1;
        best_W = [];
        best_B = [];

        for idx = remaining
            B_alpha = B_all(idx, :); % row vector
            new_B = [B_g; B_alpha];

            % Compute LRA-MMSE weights for this candidate
            Cn_cand = new_B * Cn_r * new_B';
            Cz_cand = new_B * H_r * Cx_r * H_r' * new_B' + Cn_cand;
            K_cand  = diag(1 ./ sqrt(diag(Cz_cand)));
            Czqx_cand = sqrt(2 / pi) * K_cand * new_B * H_r * Cx_r;
            Czq_cand  = (2 / pi) * asin(K_cand * real(Cz_cand) * K_cand);
            W_cand    = pinv(Czq_cand) * Czqx_cand;

            % MSE for this candidate
            mse_cand = trace(Cx_r) - 2 * trace(W_cand * Czqx_cand') + ...
                       trace(W_cand * Czq_cand * W_cand');

            if mse_cand < best_mse
                best_mse = mse_cand;
                best_idx = idx;
                best_W = W_cand;
                best_B = new_B;
            end
        end

        % Update selection with best candidate of this iteration
        remaining(remaining == best_idx) = [];
        B_g = best_B;
        W_LRA_MMSE_g = best_W;
        MSE_1 = best_mse;
    end
end
