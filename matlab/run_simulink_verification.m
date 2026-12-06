function run_simulink_verification()
% Build a 2-us fixed-step Simulink model invoking the binary-protected
% step module (icfcvc_sim_step.p) across SCR = [1.15, 1.45, 1.90, 2.15]
% and export time-aligned terminal trajectories to ../results/rerun/.

here = fileparts(mfilename('fullpath'));
addpath(here);
outDir = fullfile(fileparts(here), 'results', 'rerun');
if ~exist(outDir, 'dir')
    mkdir(outDir);
end

mdl = 'Simulink_EMT_Validation';
if bdIsLoaded(mdl)
    close_system(mdl, 0);
end
load_system('simulink');
new_system(mdl);
cleanObj = onCleanup(@() close_system(mdl, 0));

ws = get_param(mdl, 'ModelWorkspace');
assignin(ws, 'scrValue', 2.15);

add_block('simulink/Sources/Constant', [mdl '/SCR_Setting'], ...
    'Value', 'scrValue', 'SampleTime', '2e-6', 'Position', [40 70 130 100]);
add_block('simulink/User-Defined Functions/Interpreted MATLAB Function', ...
    [mdl '/Protected_Converter_Plant'], ...
    'MATLABFcn', 'icfcvc_sim_step', ...
    'OutputDimensions', '5', ...
    'Output1D', 'on', ...
    'SampleTime', '2e-6', ...
    'Position', [200 60 390 110]);
add_block('simulink/Sinks/To Workspace', [mdl '/Terminal_Scope'], ...
    'VariableName', 'simOut', ...
    'SaveFormat', 'Timeseries', ...
    'Decimation', '10', ...
    'MaxDataPoints', 'inf', ...
    'Position', [460 68 575 102]);

add_line(mdl, 'SCR_Setting/1', 'Protected_Converter_Plant/1');
add_line(mdl, 'Protected_Converter_Plant/1', 'Terminal_Scope/1');

set_param(mdl, ...
    'Solver', 'FixedStepDiscrete', ...
    'SolverType', 'Fixed-step', ...
    'FixedStep', '2e-6', ...
    'StopTime', '0.42', ...
    'ReturnWorkspaceOutputs', 'on', ...
    'SaveTime', 'off', ...
    'SaveOutput', 'off');

colNames = {'time_s', 'v_mag_pu', 'angle_error_deg', 'i_mag_pu', 'i_inst_mag_pu', 'running_peak_pu'};
for scr = [1.15, 1.45, 1.90, 2.15]
    icfcvc_sim_step(-1); % Reset persistent plant states before each run
    assignin(ws, 'scrValue', scr);
    res = sim(mdl);
    sig = res.simOut;
    vals = reshape(sig.Data, [], 5);
    if size(sig.Data, 1) ~= numel(sig.Time)
        vals = reshape(sig.Data, 5, []).';
    end
    assert(size(vals, 1) == 21001 && all(isfinite(vals), 'all'));
    tbl = array2table([sig.Time(:), vals], 'VariableNames', colNames);
    outCsv = fullfile(outDir, sprintf('simulink_%.2f.csv', scr));
    writetable(tbl, outCsv);
    fprintf('[Simulink EMT] SCR = %.2f: V_end = %.6f pu, I_peak = %.6f pu\n', ...
        scr, vals(end, 1), vals(end, 5));
end
end
