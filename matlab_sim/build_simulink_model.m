function build_simulink_model()
% BUILD_SIMULINK_MODEL  Generates triage_capacity_model.slx -- a real
% Simulink model of the rural screening-camp capacity simulation,
% requested to give the MathWorks problem statement a genuine Simulink
% artifact alongside the plain-MATLAB engine in run_camp_simulation.m.
%
% Requires MATLAB + base Simulink (no SimEvents, no Stateflow, no other
% toolbox). This machine only has GNU Octave, which cannot open or run
% Simulink models -- so this script has been hand-written against the
% documented Simulink block-programming API (new_system/add_block/
% add_line/set_param) but has NOT been executed or opened in real
% Simulink. Run it once yourself before presenting; see the checklist
% at the bottom of this file.
%
% WHAT IT DOES NOT DO: it does not reimplement the simulation. It calls
% the exact same, already-validated params.m / run_camp_simulation.m
% used by triage_capacity_sim.m, in the model's InitFcn callback, and
% wires the results into Simulink Scope/Display blocks. Every number
% shown in the model is produced by the identical engine already
% validated in output/eval/... and matlab_sim/results.json -- this adds
% a Simulink front end, it does not add a new model of the system.
%
% Usage (in MATLAB, with this folder on the path or as the current
% folder):
%   build_simulink_model();
%   open_system('triage_capacity_model');   % if not already open
%   sim('triage_capacity_model');            % or just press Run in the GUI
%
% Then edit the two yellow Constant blocks (patients/hour, doctors) and
% re-run to see the KPI displays and scopes update -- this is the
% "what if we had 2 doctors instead of 1" question from
% compare_doctor_scenarios.m, made interactive.

    model_name = 'triage_capacity_model';

    if bdIsLoaded(model_name)
        close_system(model_name, 0);
    end
    new_system(model_name);
    open_system(model_name);

    % --- Layout helper ----------------------------------------------------
    % Simple grid: column x row -> [left top right bottom]. Keeps every
    % add_block call below free of hand-picked pixel coordinates.
    col_w = 200; row_h = 70; blk_w = 150; blk_h = 40;
    pos = @(col, row) [40 + (col-1)*col_w, 60 + (row-1)*row_h, ...
                        40 + (col-1)*col_w + blk_w, 60 + (row-1)*row_h + blk_h];

    % All blocks below are created and wired using short, slash-free
    % internal names (e.g. 'KPI_1_Display'). Passing a 'Name' at creation
    % time is deliberately AVOIDED when the destination path already
    % encodes the name -- add_block's precedence between the two is not
    % something this script can verify without MATLAB, so instead every
    % block is (1) created, (2) wired with add_line while its name is
    % still the simple internal one, and only THEN (3) renamed to a
    % human-readable label. Renaming after wiring is safe: Simulink lines
    % are tracked by internal handle, not by name string, so a later
    % rename cannot silently break a connection made earlier.
    rename_later = {};  % Nx2: {internal_path, human_label}

    % --- Scenario parameters (user-editable, read back in InitFcn) ---------
    add_block('simulink/Sources/Constant', [model_name '/PatientsPerHourParam'], ...
        'Position', pos(1, 1), 'Value', '12');
    add_block('simulink/Sinks/Display', [model_name '/PatientsPerHourDisplay'], ...
        'Position', pos(2, 1));
    add_line(model_name, 'PatientsPerHourParam/1', 'PatientsPerHourDisplay/1');
    rename_later(end+1, :) = {'PatientsPerHourDisplay', 'Patients per hour (input)'};

    add_block('simulink/Sources/Constant', [model_name '/NumDoctorsParam'], ...
        'Position', pos(1, 2), 'Value', '1');
    add_block('simulink/Sinks/Display', [model_name '/NumDoctorsDisplay'], ...
        'Position', pos(2, 2));
    add_line(model_name, 'NumDoctorsParam/1', 'NumDoctorsDisplay/1');
    rename_later(end+1, :) = {'NumDoctorsDisplay', 'Doctors staffed (input)'};

    % --- Waveform outputs: mirror throughput_report.png's two panels -------
    add_block('simulink/Sources/From Workspace', [model_name '/ScreeningWaitData'], ...
        'Position', pos(1, 4), 'VariableName', 'screening_wait_data');
    add_block('simulink/Sinks/Scope', [model_name '/ScreeningWaitScope'], ...
        'Position', pos(2, 4));
    add_line(model_name, 'ScreeningWaitData/1', 'ScreeningWaitScope/1');
    rename_later(end+1, :) = {'ScreeningWaitScope', 'Screening wait min vs arrival hr'};

    add_block('simulink/Sources/From Workspace', [model_name '/ReviewWaitData'], ...
        'Position', pos(1, 5), 'VariableName', 'review_wait_data');
    add_block('simulink/Sinks/Scope', [model_name '/ReviewWaitScope'], ...
        'Position', pos(2, 5));
    add_line(model_name, 'ReviewWaitData/1', 'ReviewWaitScope/1');
    rename_later(end+1, :) = {'ReviewWaitScope', 'Doctor-review wait min vs ready hr'};

    % --- KPI dashboard: one Constant+Display pair per headline number ------
    kpis = {
        'kpi_throughput_per_hour',      'Throughput (patients per hr)'
        'kpi_mean_screening_wait_min',  'Mean screening wait (min)'
        'kpi_p95_screening_wait_min',   'P95 screening wait (min)'
        'kpi_urgent_pct',               'Referred for doctor review (pct)'
        'kpi_mean_review_wait_min',     'Mean doctor-review wait (min)'
        'kpi_review_backlog',           'Review backlog beyond sim day'
        'kpi_processed_within_day_pct', 'Processed within simulated day (pct)'
        'kpi_stations_needed',          'Stations needed for 100000 per yr'
        'kpi_doctors_needed_total',     'Doctors needed system-wide'
    };
    for k = 1:size(kpis, 1)
        var_name = kpis{k, 1};
        label = kpis{k, 2};
        const_name = ['KPI_' num2str(k) '_Const'];
        disp_name = ['KPI_' num2str(k) '_Display'];
        add_block('simulink/Sources/Constant', [model_name '/' const_name], ...
            'Position', pos(3, k), 'Value', var_name);
        add_block('simulink/Sinks/Display', [model_name '/' disp_name], ...
            'Position', pos(4, k));
        add_line(model_name, [const_name '/1'], [disp_name '/1']);
        rename_later(end+1, :) = {disp_name, label};
    end

    % --- Apply the human-readable labels now that every line is wired ------
    for k = 1:size(rename_later, 1)
        set_param([model_name '/' rename_later{k, 1}], 'Name', rename_later{k, 2});
    end

    % --- InitFcn: run the EXISTING validated engine, publish its outputs ---
    % to the base workspace under the exact variable names the blocks
    % above reference. No new simulation logic lives here -- this only
    % calls params.m / run_camp_simulation.m (already used and validated
    % by triage_capacity_sim.m) and unpacks their outputs.
    init_fcn = strjoin({
        'model_dir = fileparts(get_param(bdroot, ''FileName''));'
        'if isempty(model_dir); model_dir = pwd; end'
        'addpath(model_dir);'
        ''
        'p = params();'
        ''
        '% Read the two editable scenario-parameter blocks.'
        'num_doctors_override = str2double(get_param([bdroot ''/NumDoctorsParam''], ''Value''));'
        'if ~isnan(num_doctors_override) && num_doctors_override >= 1'
        '    p.num_doctors = round(num_doctors_override);'
        'end'
        'pph_override = str2double(get_param([bdroot ''/PatientsPerHourParam''], ''Value''));'
        'if ~isnan(pph_override) && pph_override > 0'
        '    p.patients_per_hour = pph_override;'
        'end'
        ''
        '[results, raw] = run_camp_simulation(p);'
        ''
        'screening_wait_data = [raw.arrival_times_hr, raw.screening_wait_hr * 60];'
        'if any(raw.is_urgent)'
        '    review_wait_data = [raw.review_ready_hr, raw.review_wait_hr * 60];'
        'else'
        '    review_wait_data = [0, 0];'
        'end'
        ''
        'kpi_throughput_per_hour      = results.throughput_per_hour;'
        'kpi_mean_screening_wait_min  = results.mean_screening_wait_min;'
        'kpi_p95_screening_wait_min   = results.p95_screening_wait_min;'
        'kpi_urgent_pct               = results.urgent_pct;'
        'kpi_mean_review_wait_min     = results.mean_review_wait_min;'
        'kpi_review_backlog           = results.review_backlog_beyond_sim;'
        'kpi_processed_within_day_pct = results.processed_within_day_pct;'
        ''
        '% Annual-scale numbers -- same formula as annual_capacity_scenario.m,'
        '% inlined so opening this model does not also overwrite that'
        '% script''s JSON output file as a side effect.'
        'station_annual_capacity = p.patients_per_hour * p.sim_hours * p.operating_days_per_year;'
        'kpi_stations_needed = ceil(100000 / station_annual_capacity);'
        'kpi_doctors_needed_total = kpi_stations_needed * p.num_doctors;'
    }, newline);
    set_param(model_name, 'InitFcn', init_fcn);

    % Give the scopes enough simulated duration to show the whole patient
    % stream (StopTime is evaluated in the base workspace after InitFcn
    % has run, so referencing screening_wait_data here is valid).
    set_param(model_name, 'StopTime', ...
        'max([screening_wait_data(:,1); review_wait_data(:,1); 0.1])');

    % --- Title annotation (cosmetic only -- must never break the build) ----
    % API for freeform diagram text has changed across MATLAB releases, so
    % this is best-effort: if it errors on your version, the functional
    % model above is already complete and unaffected.
    try
        ann = Simulink.Annotation([model_name '/Rural DR-Screening Camp -- Capacity Model  |  edit the two parameter blocks below, then Run']);
        ann.Position = [40, 10];
    catch
        fprintf('(Cosmetic title annotation skipped -- Simulink.Annotation unavailable on this version. Model is otherwise complete.)\n');
    end

    % --- Save --------------------------------------------------------------
    out_dir = fileparts(mfilename('fullpath'));
    save_system(model_name, fullfile(out_dir, [model_name '.slx']));
    fprintf('Wrote %s.slx to %s\n', model_name, out_dir);
    fprintf('\nNOT YET RUN OR OPENED in real Simulink (this machine has only Octave).\n');
    fprintf('Before presenting, please:\n');
    fprintf('  1. Open %s.slx in MATLAB.\n', model_name);
    fprintf('  2. Press Run (or call sim(''%s'')).\n', model_name);
    fprintf('  3. Confirm the KPI displays match matlab_sim/results.json:\n');
    fprintf('     throughput_per_hour, mean_screening_wait_min, urgent_pct, etc.\n');
    fprintf('  4. Edit NumDoctorsParam to 2 or 3 and re-run to see doctors_needed_total\n');
    fprintf('     and the review-wait scope respond -- this is compare_doctor_scenarios.m''s\n');
    fprintf('     story, made interactive.\n');
end
