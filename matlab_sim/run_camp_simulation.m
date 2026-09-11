function [results, raw] = run_camp_simulation(p)
% RUN_CAMP_SIMULATION  Core rural DR-screening camp simulation engine.
%
% Pure computation: no printing, no file writes, no plotting -- so this
% same engine can be called once for the headline demo run (from
% triage_capacity_sim.m) and repeatedly for staffing-scenario
% comparisons (from compare_doctor_scenarios.m) without duplicating any
% logic.
%
% Models the full pipeline requested for the SIH prototype:
%   patients/day -> image capture (with quality-gate retakes) ->
%   upload delay -> AI processing -> AI triage (severity) ->
%   [urgent cases only] doctor review (multi-server queue) ->
%   final screening output
%
% This is a CAPACITY/THROUGHPUT model, not a clinical simulation. Every
% input comes from params.m, where each is labeled MEASURED (from this
% repo's own data) or ASSUMED (a scenario placeholder for this
% simulation, not a clinical fact).
%
% Usage:
%   p = params();
%   [results, raw] = run_camp_simulation(p);
%
% results: scalar summary struct (JSON-friendly) -- total patients,
%          latency, referral rate, doctor-review bottleneck, etc.
% raw:     per-patient vectors, used for plotting by callers that want
%          more detail than the summary.

    rng(42);  % Fixed seed: every call sees the identical patient stream
              % (same arrivals, same quality-retake draws, same severity
              % draws). This matters for compare_doctor_scenarios.m --
              % scenarios must differ ONLY in the parameter being varied
              % (e.g. num_doctors), not in random noise, or the
              % comparison wouldn't be a fair one.

    total_patients = round(p.patients_per_hour * p.sim_hours);

    % --- Stage 1: patient arrivals (Poisson process) -----------------------
    mean_interarrival_hr = 1 / p.patients_per_hour;
    interarrival_hr = -mean_interarrival_hr * log(rand(total_patients, 1));
    arrival_times_hr = cumsum(interarrival_hr);

    % --- Stage 2: screening station -----------------------------------------
    % One station handles, per patient, sequentially: image capture (with
    % a retake loop on quality-gate failure) -> network/upload delay ->
    % AI inference. Modeled as a single-server FIFO queue.
    capture_time_hr = zeros(total_patients, 1);
    upload_time_hr  = zeros(total_patients, 1);
    ai_time_hr      = zeros(total_patients, 1);
    n_retakes       = zeros(total_patients, 1);
    severity        = zeros(total_patients, 1);

    for i = 1:total_patients
        % Retake loop: each capture attempt independently passes the
        % quality gate with probability quality_pass_rate (MEASURED --
        % see params.m).
        attempts = 1;
        while rand() > p.quality_pass_rate && attempts < 10
            attempts = attempts + 1;
        end
        n_retakes(i) = attempts - 1;

        capture_min = max(0.1, p.capture_time_mean_min + p.capture_time_std_min * randn()) * attempts;
        upload_sec  = max(0.5, p.upload_delay_mean_sec + p.upload_delay_std_sec * randn());

        capture_time_hr(i) = capture_min / 60;
        upload_time_hr(i)  = upload_sec / 3600;
        ai_time_hr(i)       = p.ai_inference_time_sec / 3600;

        severity(i) = weighted_draw(p.grade_distribution);
    end

    service_time_hr = capture_time_hr + upload_time_hr + ai_time_hr;

    % Single-server FIFO queue via the Lindley recursion:
    %   departure(i) = max(arrival(i), departure(i-1)) + service_time(i)
    departure_hr = zeros(total_patients, 1);
    screening_wait_hr = zeros(total_patients, 1);
    departure_hr(1) = arrival_times_hr(1) + service_time_hr(1);
    for i = 2:total_patients
        start_service = max(arrival_times_hr(i), departure_hr(i - 1));
        screening_wait_hr(i) = start_service - arrival_times_hr(i);
        departure_hr(i) = start_service + service_time_hr(i);
    end

    is_urgent = ismember(severity, p.urgent_grades);

    % --- Stage 3: doctor review (multi-server queue) --------------------------
    % Only urgent-flagged patients enter this stage. Each becomes "ready"
    % for review the instant they finish the screening station
    % (departure_hr). Because Stage 2 is a single-server FIFO queue,
    % departure_hr is already sorted in time, so review_ready_hr is too.
    %
    % Multi-server model: each referred patient goes to whichever of
    % num_doctors becomes free soonest (a standard greedy multi-server
    % queue -- easy to explain: "the next free doctor takes the next
    % case"). This is where a review-capacity bottleneck actually shows
    % up, which a single aggregate percentage never could.
    review_ready_hr = departure_hr(is_urgent);
    n_referred = numel(review_ready_hr);

    doctor_free_hr = zeros(1, p.num_doctors);
    review_wait_hr = zeros(n_referred, 1);
    review_departure_hr = zeros(n_referred, 1);
    for i = 1:n_referred
        [earliest_free, doc_idx] = min(doctor_free_hr);
        start_review = max(review_ready_hr(i), earliest_free);
        review_wait_hr(i) = start_review - review_ready_hr(i);
        review_time_hr = max(0.5, p.doctor_review_time_mean_min + p.doctor_review_time_std_min * randn()) / 60;
        review_departure_hr(i) = start_review + review_time_hr;
        doctor_free_hr(doc_idx) = review_departure_hr(i);
    end

    % --- Final screening output time, per patient --------------------------
    % Non-urgent patients: done when the screening station finishes them.
    % Urgent patients: done when their doctor review finishes.
    final_output_hr = departure_hr;
    urgent_idx = find(is_urgent);
    final_output_hr(urgent_idx) = review_departure_hr;
    total_latency_hr = final_output_hr - arrival_times_hr;

    % --- Summary metrics (results: scalar, JSON-friendly) --------------------
    results = struct();
    results.total_patients = total_patients;
    results.sim_hours = p.sim_hours;
    results.num_doctors = p.num_doctors;

    results.throughput_per_hour = total_patients / departure_hr(end);

    results.mean_screening_wait_min = mean(screening_wait_hr) * 60;
    results.p95_screening_wait_min = simple_prctile(screening_wait_hr, 95) * 60;
    results.mean_retakes = mean(n_retakes);

    results.mean_capture_time_min = mean(capture_time_hr) * 60;
    results.mean_upload_time_sec = mean(upload_time_hr) * 3600;
    results.mean_ai_time_sec = mean(ai_time_hr) * 3600;
    results.total_ai_compute_min = sum(ai_time_hr) * 60;

    results.urgent_count = n_referred;
    results.urgent_pct = 100 * n_referred / total_patients;

    if n_referred > 0
        results.mean_review_wait_min = mean(review_wait_hr) * 60;
        results.p95_review_wait_min = simple_prctile(review_wait_hr, 95) * 60;
        results.review_backlog_beyond_sim = sum(review_departure_hr > p.sim_hours);
    else
        results.mean_review_wait_min = 0;
        results.p95_review_wait_min = 0;
        results.review_backlog_beyond_sim = 0;
    end

    % "Average system latency" = arrival to FINAL screening output,
    % accounting for doctor review when it applies -- the single number
    % that best answers "how long does one patient's whole visit take?"
    results.mean_system_latency_min = mean(total_latency_hr) * 60;
    results.p95_system_latency_min = simple_prctile(total_latency_hr, 95) * 60;

    results.processed_within_day = sum(final_output_hr <= p.sim_hours);
    results.processed_within_day_pct = 100 * results.processed_within_day / total_patients;

    % --- Raw per-patient vectors, for callers that want to plot detail -----
    raw = struct();
    raw.arrival_times_hr = arrival_times_hr;
    raw.screening_wait_hr = screening_wait_hr;
    raw.departure_hr = departure_hr;
    raw.is_urgent = is_urgent;
    raw.review_ready_hr = review_ready_hr;
    raw.review_wait_hr = review_wait_hr;
    raw.review_departure_hr = review_departure_hr;
    raw.final_output_hr = final_output_hr;
    raw.total_latency_hr = total_latency_hr;
end


function grade = weighted_draw(probs)
% WEIGHTED_DRAW  Draw a 0-indexed grade from a discrete distribution,
% using only base MATLAB (no randsample / Statistics Toolbox).
    r = rand();
    cum = cumsum(probs);
    idx = find(r <= cum, 1, 'first');
    if isempty(idx)
        idx = numel(probs);
    end
    grade = idx - 1;
end


function val = simple_prctile(x, pct)
% SIMPLE_PRCTILE  Minimal percentile helper (no Statistics Toolbox).
    if isempty(x)
        val = 0;
        return
    end
    xs = sort(x);
    n = numel(xs);
    idx = max(1, min(n, round(pct / 100 * n)));
    val = xs(idx);
end
