function comparison = compare_doctor_scenarios(doctor_counts)
% COMPARE_DOCTOR_SCENARIOS  Compares doctor-review staffing levels
% against the SAME simulated patient stream, under TWO scenarios:
%
%   1. Baseline (current params.m defaults) -- preserved exactly as
%      before. With default load, doctor-review demand is genuinely
%      below even a single doctor's capacity, so staffing has no
%      effect. That is the CORRECT output for that workload, not a
%      bug -- see matlab_sim/README.md for the utilization math.
%
%   2. Busy-day stress scenario (ASSUMED, labeled below) -- a busier,
%      higher-referral day chosen specifically to push the doctor-
%      review stage into a genuine queue, so staffing visibly matters.
%      This does NOT change run_camp_simulation.m's logic; it only
%      changes which parameters are fed into it.
%
% Reuses run_camp_simulation.m for both blocks (no duplicated engine
% logic). Every scenario uses the same random seed internally, so
% patient arrivals/retakes/severity draws are IDENTICAL within each
% block across doctor counts -- only num_doctors changes there.
%
% This is a CAPACITY/THROUGHPUT model, not a clinical simulation. See
% params.m for which inputs are MEASURED vs. ASSUMED scenario
% placeholders.
%
% Usage:
%   comparison = compare_doctor_scenarios();          % default: [1 2 3]
%   comparison = compare_doctor_scenarios([1 2 3 4]); % custom staffing levels
%
% Writes doctor_scenarios_comparison.png and .json next to this file.

    if nargin < 1 || isempty(doctor_counts)
        doctor_counts = [1, 2, 3];
    end

    baseline_p = params();

    % --- Busy-day stress scenario parameters (ASSUMED) -----------------------
    % Chosen to isolate the doctor-review stage specifically: patients_per_hour
    % is raised but kept below the screening station's stability limit (so
    % screening-station wait doesn't explode and swamp the doctor-review
    % signal we're trying to demonstrate); referral share and review time are
    % raised to represent a harder case-mix day. These are illustrative
    % scenario values for demonstrating the staffing effect, not a forecast.
    busy_p = baseline_p;
    busy_p.patients_per_hour = 14;                    % ASSUMED: busier day
    busy_p.grade_distribution = [0.25, 0.10, 0.20, 0.25, 0.20];  % ASSUMED: harder case-mix
    busy_p.doctor_review_time_mean_min = 6.0;         % ASSUMED: harder cases take longer to review

    fprintf('=== Scenario 1: Baseline (current params.m defaults) ===\n');
    baseline = run_scenario_block(baseline_p, doctor_counts);

    fprintf('\n=== Scenario 2: Busy-day stress scenario (ASSUMED -- see comments in this file) ===\n');
    busy = run_scenario_block(busy_p, doctor_counts);

    comparison = struct();
    comparison.doctor_counts = doctor_counts;
    comparison.baseline = baseline;
    comparison.busy = busy;

    out_dir = fileparts(mfilename('fullpath'));

    fig = figure('Visible', 'off');

    subplot(2, 2, 1);
    bar(doctor_counts, baseline.mean_review_wait_min);
    xlabel('Number of doctors'); ylabel('Mean review wait (min)');
    title('Baseline: review wait vs. staffing'); grid on;

    subplot(2, 2, 2);
    bar(doctor_counts, baseline.review_backlog);
    xlabel('Number of doctors'); ylabel('Backlog (patients)');
    title('Baseline: backlog vs. staffing'); grid on;

    subplot(2, 2, 3);
    bar(doctor_counts, busy.mean_review_wait_min);
    xlabel('Number of doctors'); ylabel('Mean review wait (min)');
    title('Busy day: review wait vs. staffing'); grid on;

    subplot(2, 2, 4);
    bar(doctor_counts, busy.review_backlog);
    xlabel('Number of doctors'); ylabel('Backlog (patients)');
    title('Busy day: backlog vs. staffing'); grid on;

    saveas(fig, fullfile(out_dir, 'doctor_scenarios_comparison.png'));
    close(fig);

    fid = fopen(fullfile(out_dir, 'doctor_scenarios_comparison.json'), 'w');
    fprintf(fid, '%s', jsonencode(comparison));
    fclose(fid);

    fprintf('\nWrote doctor_scenarios_comparison.png and .json to %s\n', out_dir);
end


function scenario = run_scenario_block(base_p, doctor_counts)
% RUN_SCENARIO_BLOCK  Runs run_camp_simulation.m once per doctor count
% for a single scenario's parameters, prints its table, and returns a
% struct of result arrays. Shared by both scenarios above so the
% printing/collection logic isn't duplicated.

    n = numel(doctor_counts);
    mean_review_wait = zeros(1, n);
    p95_review_wait = zeros(1, n);
    backlog = zeros(1, n);
    throughput = zeros(1, n);
    processed_pct = zeros(1, n);
    system_latency = zeros(1, n);

    fprintf('%-10s %-18s %-22s %-10s %-20s %-18s\n', ...
        'Doctors', 'Mean rvw wait (m)', '95th pct rvw wait (m)', 'Backlog', ...
        'Processed same-day', 'Sys latency (m)');

    for k = 1:n
        p = base_p;
        p.num_doctors = doctor_counts(k);
        results = run_camp_simulation(p);

        mean_review_wait(k) = results.mean_review_wait_min;
        p95_review_wait(k) = results.p95_review_wait_min;
        backlog(k) = results.review_backlog_beyond_sim;
        throughput(k) = results.throughput_per_hour;
        processed_pct(k) = results.processed_within_day_pct;
        system_latency(k) = results.mean_system_latency_min;

        fprintf('%-10d %-18.1f %-22.1f %-10d %-19.1f%% %-18.1f\n', ...
            doctor_counts(k), mean_review_wait(k), p95_review_wait(k), ...
            backlog(k), processed_pct(k), system_latency(k));

        if k == 1
            referred_count = results.urgent_count;
            total_count = results.total_patients;
            referral_pct = results.urgent_pct;
        end
    end

    varies = any(mean_review_wait ~= mean_review_wait(1));
    fprintf('(%d of %d patients/day referred, %.1f%%. Staffing effect visible in this scenario: %s)\n', ...
        referred_count, total_count, referral_pct, tern(varies, 'YES', 'no -- workload below capacity even at min staffing'));

    scenario = struct();
    scenario.doctor_counts = doctor_counts;
    scenario.mean_review_wait_min = mean_review_wait;
    scenario.p95_review_wait_min = p95_review_wait;
    scenario.review_backlog = backlog;
    scenario.throughput_per_hour = throughput;
    scenario.processed_within_day_pct = processed_pct;
    scenario.mean_system_latency_min = system_latency;
    scenario.referred_count = referred_count;
    scenario.total_patients = total_count;
    scenario.referral_pct = referral_pct;
end


function out = tern(cond, a, b)
% TERN  Tiny ternary helper (base MATLAB has no ?: operator).
    if cond
        out = a;
    else
        out = b;
    end
end
