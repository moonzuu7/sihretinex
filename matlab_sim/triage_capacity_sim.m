function results = triage_capacity_sim(p)
% TRIAGE_CAPACITY_SIM  Rural DR-screening camp capacity simulation --
% headline single-run report.
%
% Plain MATLAB, no toolboxes required (no Simulink, no SimEvents, no
% Statistics Toolbox). Runs the full pipeline once via
% run_camp_simulation.m:
%   patients/day -> image capture (with quality-gate retakes) ->
%   upload delay -> AI processing -> AI triage (severity) ->
%   [urgent cases only] doctor review -> final screening output
%
% This is a CAPACITY/THROUGHPUT model, not a clinical simulation, and
% every input (see params.m) is a labeled MEASURED or ASSUMED value --
% ASSUMED values are scenario placeholders for this simulation, not
% clinical facts.
%
% Usage:
%   results = triage_capacity_sim();     % uses params() defaults
%   results = triage_capacity_sim(p);    % or pass a custom params struct
%
% Writes results.json and throughput_report.png next to this file.
%
% For a staffing-scenario comparison (e.g. "what if we had 2 doctors
% instead of 1?"), see compare_doctor_scenarios.m -- it reuses this same
% engine (run_camp_simulation.m) rather than duplicating any logic.

    if nargin < 1 || isempty(p)
        p = params();
    end

    [results, raw] = run_camp_simulation(p);

    % --- Save results for the pitch deck / dashboard -----------------------
    out_dir = fileparts(mfilename('fullpath'));
    fid = fopen(fullfile(out_dir, 'results.json'), 'w');
    fprintf(fid, '%s', jsonencode(results));
    fclose(fid);

    % --- Plot: both pipeline stages, so the doctor-review bottleneck is ----
    % visible right next to the screening-station wait, not buried in a
    % single number.
    fig = figure('Visible', 'off');

    subplot(2, 1, 1);
    plot(raw.arrival_times_hr, raw.screening_wait_hr * 60, '-o');
    xlabel('Patient arrival time (hours into camp)');
    ylabel('Screening wait (min)');
    title('Screening-station wait time (prototype)');
    grid on;

    subplot(2, 1, 2);
    if any(raw.is_urgent)
        plot(raw.review_ready_hr, raw.review_wait_hr * 60, '-o', 'Color', [0.85, 0.33, 0.10]);
    else
        text(0.5, 0.5, 'No urgent referrals in this run', ...
            'HorizontalAlignment', 'center');
    end
    xlabel('Time patient becomes ready for doctor review (hours)');
    ylabel('Doctor-review wait (min)');
    title(sprintf('Doctor-review wait time -- %d doctor(s) (prototype)', p.num_doctors));
    grid on;

    saveas(fig, fullfile(out_dir, 'throughput_report.png'));
    close(fig);

    % --- Console report, covering every output the SIH deck needs ----------
    fprintf('Simulated %d patients over %.1f hours (%d doctor(s) for review)\n', ...
        results.total_patients, results.sim_hours, results.num_doctors);
    fprintf('\n-- Screening station --\n');
    fprintf('Throughput: %.2f patients/hour\n', results.throughput_per_hour);
    fprintf('Mean screening wait: %.1f min (95th pct: %.1f min)\n', ...
        results.mean_screening_wait_min, results.p95_screening_wait_min);
    fprintf('Mean retakes per patient: %.2f (from MEASURED %.1f%% first-pass quality rate)\n', ...
        results.mean_retakes, p.quality_pass_rate * 100);
    fprintf('Mean capture time: %.2f min | Mean upload delay: %.1f s | Mean AI processing time: %.2f s\n', ...
        results.mean_capture_time_min, results.mean_upload_time_sec, results.mean_ai_time_sec);
    fprintf('Total AI compute time across all patients: %.1f min\n', results.total_ai_compute_min);

    fprintf('\n-- AI triage / doctor review --\n');
    fprintf('Referred for doctor review: %d of %d patients (%.1f%%)\n', ...
        results.urgent_count, results.total_patients, results.urgent_pct);
    fprintf('Mean doctor-review wait: %.1f min (95th pct: %.1f min)\n', ...
        results.mean_review_wait_min, results.p95_review_wait_min);
    fprintf('Referred patients NOT reviewed within the simulated day (backlog): %d\n', ...
        results.review_backlog_beyond_sim);

    fprintf('\n-- Overall --\n');
    fprintf('Average system latency (arrival to final screening output): %.1f min (95th pct: %.1f min)\n', ...
        results.mean_system_latency_min, results.p95_system_latency_min);
    fprintf('Patients successfully processed within the simulated day: %d of %d (%.1f%%)\n', ...
        results.processed_within_day, results.total_patients, results.processed_within_day_pct);

    fprintf('\nWrote results.json and throughput_report.png to %s\n', out_dir);
end
