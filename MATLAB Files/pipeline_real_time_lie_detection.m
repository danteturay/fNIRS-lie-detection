% LUMO pipeline
%
% This program shows the basic pipeline to produce the differential 
% concentrations for the lie detection task
%
% PROTOCOL 
%   The subject either told the truth (condition 1) or Lie (condition 2) 
%   during a quesionair. 32s of awnsering quesitons followed by a 32 s
%   recovery period. Each condition was repeated 5 times for a total of 10 
%   trails.
%   
% PIPELINE SECTIONS
% (A) Convertion from .lufr  to .nirs files. This step also shows how to: 
%     (1) Include subject-specific information about the location of the
%         optodes.
%     (2) Limit the number of channels such that the maximum source-
%         detector separation is less than certain threshold
%         (useful to reduce the processing time in calculating the Jacobian
%         and memory space of reconstructed HbO and HbR changes)
% (B) Data processing (resampling, channel prunning, wavelet motion 
%     correction (optional), motion detection, and filtering)
%
%
% DEPENDENCIES
% You should have installed or added to the MATLAB path the following:
%
%      Toolbox      |        Function       |                Address
%  -----------------+-----------------------+-----------------------------------------------
%    Lumomat        | LUMO file conversion  | https://github.com/Gowerlabs/lumomat
%  -----------------+-----------------------+-----------------------------------------------
%    Homer2         | fNIRS data processing | http://openfnirs.org/software/homer/
%  -----------------+-----------------------+-----------------------------------------------
%    DOTHUB toolbox |                       | https://github.com/DOT-HUB/DOT-HUB_toolbox
%                   |   3D reconstruction   |
%    TOAST++        |                       | http://web4.cs.ucl.ac.uk/research/vis/toast/
%  -----------------+-----------------------+-----------------------------------------------
%
% DATA FILES
% Make sure you have the following files:
%    - motor_data.lufr
%    - subject_specific_optode_location.JSON
% Otherwise contact Gowerlabs, Ltd. for support (support@gowerlabs.co.uk).
%
% Copyright (c) 2022 Gowerlabs, Ltd.
% Created By: Ernesto E. Vidal Rosas and Dante Turay

%% Specify paths and data conversion
rewrite = 0;
% This path should address the DOTHUB-toolbox folder where the MNI Atlas is
% located
if ispc % This is the path that points out to the location of the data example in DOT-HUB toolbox
    origMeshFileName = '/Users/danteturay/Documents/MATLAB/DOT-HUB_toolbox-master/ExampleMeshes/AdultMNI152.mshs';
else
    origMeshFileName = '/Users/ernestoeliasvidalrosas/Documents/GitHub/DOT-HUB_toolbox/ExampleMeshes/AdultMNI152.mshs';
end
%      Experiment ID   Filename
DATA = {
     1,     'participant1',526,572;
     2,     'participant2',540,572;
     3,     'participant3',20,80;
     4,     'participant4',510,560;
     5,     'participant5',300,360;
     6,     'participant6',190,250;
     7,     'participant7',320,380;
     8,     'participant8',628,688;
     9,     'participant9',108,164;
    10,     'ErnestoTest',165,196;
        };

ID = 1;
pathfile = ['participant',num2str(ID),filesep,'data',filesep];
FileName = DATA{ID , 2};  % .LUFR file

nirsFileName = [pathfile,FileName,'.nirs'];
if exist(nirsFileName,'file')==2
    nirs = load(nirsFileName,'-mat');
else
    
  % Set file names required to convert from .LUFR to .NIRS
    lufrFileName = [pathfile,FileName,'.lufr'];

  % Extract data
%   layoutFileName = [pathfile,'GA00310.JSON'];
  data = LumoData(lufrFileName);%'layout',layoutFileName);    
  %data = LumoData(lufrFileName);   

  % Generate nirs file
    nirs = data.write_NIRS(nirsFileName, 'sd_style', 'flat'); 

    %% This code rotates the headband sources and detectors numbering 180 degrees
    %        1  2  3  4  5  6  7  8  9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24
    rels = [16 17 18 13 14 15 10 11 12  7  8  9  4  5  6  1  2  3];
    reld = [21 22 23 24 17 18 19 20 13 14 15 16  9 10 11 12  5  6  7  8  1  2  3  4];
    tmp_SrcPos = zeros(nirs.SD3D.nSrcs,3);
    tmp_DetPos = zeros(nirs.SD3D.nDets,3);
    for i=1:(nirs.SD3D.nSrcs)/3
      % Define source-detector plane
        p0 = nirs.SD3D.DetPos((i-1)*4+3,:);
        p1 = nirs.SD3D.SrcPos((i-1)*3+1,:);
        p2 = nirs.SD3D.SrcPos((i-1)*3+2,:);
        p3 = nirs.SD3D.SrcPos((i-1)*3+3,:);

      % Get source/detector positions in normalised coordinates
        n = cross(p3-p1,p2-p1);
        n = n/norm(n);
        u = cross(n,[0 0 1]);
        v = cross(n,u);

        % rotate sources
        S = nirs.SD3D.SrcPos((i-1)*3+(1:3),:);
        P = [p0;u;v]'\S';
        P = P(2:3,:)';
        out = rotz([P zeros(3,1)],180);
        ps = p0 + out(:,1)*u + out(:,2)*v;
        tmp_SrcPos(rels((i-1)*3+(1:3)),:) = ps;
        % rotate detectors
        D = nirs.SD3D.DetPos((i-1)*4+(1:4),:);
        P = [p0;u;v]'\D';
        P = P(2:3,:)';
        out = rotz([P zeros(4,1)],180);
        pd = p0 + out(:,1)*u + out(:,2)*v;
        tmp_DetPos(reld((i-1)*4+(1:4)),:) = pd;
        % % Visualisation of changes
        % if i==1,FS = 14;figure,end
        % [xx,yy] = meshgrid(-10:10);
        % p = p0 + xx(:)*u + yy(:)*v;
        % xg = reshape(p(:,1),size(xx,1),[]);
        % yg = reshape(p(:,2),size(xx,1),[]);
        % zg = reshape(p(:,3),size(xx,1),[]);
        % c = 'krgb';
        % plot3(xg,yg,zg,'k.'),hold on
        % for j=1:3
        %     S=nirs.SD3D.SrcPos((i-1)*3+j,:);hold on
        %     plot3(S(1),S(2),S(3),'ko','markerfacecolor',c(j),'markersize',FS)
        %     plot3(ps(j,1),ps(j,2),ps(j,3),'ks','markerfacecolor',c(j),'markersize',FS)
        %     text('Position',S+[0 0 2],'string',num2str((i-1)*3+j),'fontsize',FS)
        %     text('Position',ps(j,:)+[0 0 2],'string',num2str(rels((i-1)*3+j)),'fontsize',FS)
        % end
        % for j=1:4
        %     D=nirs.SD3D.DetPos((i-1)*4+j,:);
        %     plot3(D(1),D(2),D(3),'k^','markerfacecolor','b','markersize',FS)
        %     plot3(pd(j,1),pd(j,2),pd(j,3),'rp','markerfacecolor','b','markersize',FS)
        %     text('Position',D+[0 0 2],'string',num2str((i-1)*4+j),'fontsize',FS)
        %     text('Position',pd(j,:)+[0 0 1],'string',num2str(reld((i-1)*4+j)),'fontsize',FS+2)
        % end       
        % xlabel('x (mm)'),ylabel('y (mm)'),zlabel('z (mm)')
        % daspect([1 1 1]),grid on,grid minor
    end
    SD3D = nirs.SD3D;
    SD3D.DetPos = tmp_DetPos;
    SD3D.SrcPos = tmp_SrcPos;
    acc_imu = data.data.node_acc;
    gyr_imu = data.data.node_gyr;
    Fs_imu = data.data.node_mpu_fps;
    save(nirsFileName,'SD3D','acc_imu','gyr_imu','Fs_imu','-append')

end
% DOTHUB_dataQualityCheck([nirsFileName,'_old']);

% -------------------------Data BEFORE resampling--------------------------
figure('color','w','units','normalized','position',[0 0 1 1]);
plot(nirs.t,nirs.d,'linewidth',1),hold on,Ylim = get(gca,'Ylim');xlim(nirs.t([1 end]))
stem(nirs.t,Ylim(2)*nirs.s,'linewidth',2),xlim(nirs.t([1 end])),ylim([0 Ylim(2)])
xlabel('Time (s)'),ylabel('Intensity'),set(gca,'fontsize',16)
title(nirsFileName)
%print([pathfile,'figures',filesep,FileName,'_intensity'],'-dpng');

% -------------------------Fix event marks-------------------------
% switch ID
%     case 10, nirs.s_old = nirs.s;
%         nirs.s = zeros(size(nirs.s,1),2);
%         index = find(nirs.s_old==1);
%         nirs.s(index([1 7 11 13 19]),1) = 1;
%         nirs.s(index([3 5  9 15 17]),2) = 1;
% end

% Valid marks
nirs.s_invalid = nirs.s;
index = find(nirs.s(:,1)==1);
% trues = index([1 7 11 13 19]);
% lies = index([3 5 9 15 17]);
trues = index([1 4 6 7 10]);
lies = index([2 3 5 8 9]);
nirs.s = zeros(length(nirs.t),2);
nirs.s(trues,1) = 1; % Place the correct marks for condition 2
nirs.s(lies,2) = 1; % Place the correct marks for condition 2


% Stimulus duration
StimDuration = 32;
      
% Block start and end points
trange = [-5 55];   % Task 15 s + jittering (15 s + random 0-5 s)

%% Selection of time period for channel prunning. Resampling is optional

ss = sum(nirs.s,1);
stim_tims = zeros(max(ss),size(nirs.s,2));
for i = 1:size(nirs.s,2)
    tmp = nirs.t(find(nirs.s(:,i)));
    stim_tims(1:length(tmp),i) = tmp ;
end
fin = 1/(nirs.t(2)-nirs.t(1));
fout = 1;
t_end = nirs.t(end);
t_mpn = -1/fin:-1/fin:-20;
t_mpp = (t_end+1/fin):1/fin:(t_end+20);
Nz = length(t_mpn);
paddn = repmat(nirs.d(1,:),Nz,1);
paddp = repmat(nirs.d(end,:),Nz,1);
t_0 = [t_mpn(:); nirs.t ;t_mpp(:)];
d_0 = [paddn; nirs.d ;paddp];
[d,t] = resample(double(d_0),double(t_0)',fout);
d = interp1(t,d,round(t));
t = t(:); % Ensure t is a column vector
[~,i0] = min(abs(t));
[~,iend] = min(abs(t-t_end));
d = d(i0:iend,:);
t = t(i0:iend);
s = zeros(length(t),size(nirs.s,2));
for i = 1:size(s,2)
    stim = stim_tims(stim_tims(:,i)>0,i);
    for j = 1:length(stim)
        tmp = stim(j);
        [~,k] = min(abs(t-tmp));
        s(k,i) = 1;
    end
end
nirs.t_old = nirs.t;
nirs.d_old = nirs.d;
nirs.s_old = nirs.s;
nirs.t = t;
nirs.d = d;
nirs.s = s;
clear t d s s* t_* f* pad* d_0 i0 Nz % clear variables

% -------------------------Data AFTER resampling--------------------------
figure('color','w','units','normalized','position',[0 0 1 1]);
plot(nirs.t,nirs.d,'linewidth',1),hold on,Ylim = get(gca,'Ylim');xlim(nirs.t([1 end]))
stem(nirs.t,Ylim(2)*nirs.s,'linewidth',2),xlim(nirs.t([1 end])),ylim([0 Ylim(2)])
xlabel('Time (s)'),ylabel('Intensity'),set(gca,'fontsize',16)
title(nirsFileName)
%print([pathfile,'figures',filesep,FileName,'_resampled'],'-dpng');

% Convert to double to perform processing (filtering)
nirs.d = double(nirs.d);
nirs.t = double(nirs.t);

%% Convert from Intensity to OD data
dod = hmrIntensity2OD(nirs.d);

% Correct for "inf" in dod (if any)
for i = 1 : size(dod,2)
   ind  = find(isinf(dod(:,i)));
   indc = find(~isinf(dod(:,i)));
   for j=1:length(ind)
       dod(ind,i) = interp1(indc,dod(indc,i),ind(j));
   end
end

%% (SD) Prune Channels (d)
%#################### INSTRUCTIONS:
%             STOP the execution here
%
% Manually select time point to perform channel prunning base on good data
% You should plot your data and select a clear period with minimal motion
% artifacts. Rationale:
% (1) If your data is badly corrupted by motion artifacts in some specific
%     periods and you input the whole data for into 'enPruneChannels', then
%     you will lose a lot of channels, that otherwise could have been
%     fixed using motion artifact correction algortihms.
% (2) Therefore, manually select a clear region

% Looking a the whole time series, the following time period seems sensible
t_strt = DATA{ID,3}; % Start point
t_fnsh = DATA{ID,3}; % Final point
[~,i] = min(abs(nirs.t - t_strt) );
[~,j] = min(abs(nirs.t - t_fnsh) );
dvec = i:j;

tIncMan = ones(size(nirs.d,1),1); % Data manually excluded(=0)/included(=1)
dRange = [0 5];  % Exclusion range
SNRthresh = 12.5;   % Exclusion threshold:  mean(d)/std(d) < SNRthresh 
                    % SNR = 12.5 means that channels with a coefficient of
                    % variation (CV) larger than CV = 1/12.5 = 8 % will be
                    % discarded.
SDrange = [0 60];   % Valid SD distances. Used in paper: [0 50]
reset = 0;          % Previusly prune channels are re-consider

SD3D = enPruneChannels(nirs.d(dvec,:),nirs.SD3D,tIncMan(dvec,:),dRange,SNRthresh,SDrange,reset); 


%% Wavelet motion correction artefact (dod) (OPTIONAL)
%UNCOMMENT if your data is visibly corrupted by motion artifacts
iqr = 1.5; % Higher value deletes fewer coefficients.
siqr = num2str(iqr); siqr(siqr == '.') = 'p';
fn_wl = [pathfile,FileName,'_wavelet_iqr_',siqr];
if exist([fn_wl,'.mat'],'file') ~= 2  || rewrite == 1
     dodWavelet = hmrMotionCorrectWavelet(dod,SD3D,iqr);
     save(fn_wl,'dodWavelet');
else
    tmp = load(fn_wl,'dodWavelet');
    dodWavelet = tmp.dodWavelet;clear tmp
end

% See relevant signals using Fourier transform to choose the filter cutting
dists = DOTHUB_getSDdists(nirs.SD3D);
dists = [dists dists]';
DST = [0 10;25 30];
%figure('color','w','units','normalized','position',[0 0 1 1]);
for k=1:-2
    subplot(2,1,k)
    sel = find(SD3D.MeasListAct==1 & dists>DST(k,1)& dists<DST(k,2) & SD3D.MeasList(:,4)==1)'; 
    [f,p1]=simpleFFT(nirs.t,detrend(dod(:,sel)));
%    [f,p1w]=simpleFFT(nirs.t,detrend(dodWavelet(:,sel)));
    [~,o]=sort(p1(3,:),'ascend');
    color = jet(length(sel));
    for i=1:length(sel)
        plot(f,p1(:,o(i)),'.-','color',color(i,:)),hold on
%         plot(f,p1w(:,o(i)),'--','color',color(i,: ))
    end
    set(gca,'XScale','log')
    xlim([f(1) f(end)])
    xlabel('Frequency (Hz)'),ylabel('Power density')
    title(['Source-detector separation ',num2str(DST(k,1)),'-',num2str(DST(k,1)),' mm'])
    set(gca,'Fontsize',16),grid on
end
% ImageFileName = [pathfile,'FFT_corrected_label'];
% print(ImageFileName,'-dpng')
%% (tIncAuto) Motion Artifact detection (dod)
%   Identifies motion artifacts in an input data matrix d. If any active 
%   data channel exhibits a signal change greater than std_thresh or
%   amp_thresh, then a segment of data around that time point is marked as a
%   motion artifact

    tMotion =  0.5; % Signal change in seconds indicative of motion
                    % Typical values [0.1 0.5]
      tMask =  1.0; % Mark data +/- tMask s around identified artefact.
                    % Typical values [0.5 1]s
STDEVthresh = 20.0; % Signal > stdev_thresh * stdev(d) => artefact.
                    % Typical values[5 20]. Very large value => no artefact
  AMPthresh =  0.5; % Signal > AMPthresh => artefact.
                    % Typical values[0.01 0.3] ODs

tIncMan = ones(length(nirs.t),1);% Data manually excluded(0) or included(1)

tInc = tIncMan;%hmrMotionArtifact(dod, nirs.t, SD3D, tIncMan, tMotion, tMask, STDEVthresh, AMPthresh);
% figure,stem(nirs.s),hold on,plot(tInc,'k','LineWidth',2)
%% Stimulus exclusion
tIncAuto = tInc; % time points (#time points x 1) identified as motion 
                 % artifacts by processing stream.
tRange = [-2 StimDuration];% tRange:   an array of 2 numbers [t1 t2] specifying how many 
                        %   seconds surrounding motion artifacts, tIncMan and tIncAuto, 
                        %   to consider as excluded data and therefore exclude any stimuli 
                        %   which fall within those buffers.
                        %   Typically values are t1=-2 and t2 equal to the stimulus
                        %   duration.
[s,tRange] = enStimRejection(nirs.t,nirs.s,tIncAuto,tIncMan,tRange);
% s = nirs.s;
%Force MeasListAct to be the same across wavelengths
SD3D = DOTHUB_balanceMeasListAct(SD3D);

%Set SD2D
 SD2D = nirs.SD; 
 SD2D.MeasListAct = SD3D.MeasListAct;

 

%%  Bandpass filter, short-separation channel regression, block-averaging
% hpf = 1; % High pass filter
% lpf = 1.59; % Low pass filter
hpf = 0.01; % High pass filter
lpf = 0.20; % Low pass filter

dod = hmrBandpassFilt(dod,nirs.t, hpf, lpf );
% figure('color','w','units','normalized','position',[0 0 1 1]);
% for k=1:2
%     subplot(2,1,k)
%     sel = find(SD3D.MeasListAct==1 & dists>DST(k,1)& dists<DST(k,2) & SD3D.MeasList(:,4)==1)'; 
%     [f,p1]=simpleFFT(nirs.t,detrend(dod(:,sel)));
% %     [f,p1w]=simpleFFT(nirs.t,detrend(dodWavelet(:,sel)));
%     [~,o]=sort(p1(3,:),'ascend');
%     color = jet(length(sel));
%     for i=1:length(sel)
%         plot(f,p1(:,o(i)),'.-','color',color(i,:)),hold on
% %         plot(f,p1w(:,o(i)),'--','color',color(i,: ))
%     end
%     set(gca,'XScale','log')
%     xlim([f(1) f(end)])
%     xlabel('Frequency (Hz)'),ylabel('Power density')
%     title(['Source-detector separation ',num2str(DST(k,1)),'-',num2str(DST(k,1)),' mm'])
%     set(gca,'Fontsize',16),grid on
% end

%Regress short channels
y_reg = DOTHUB_hmrSSRegressionByChannel(dod, SD3D, 15, 4); % Global regression used for lowdensity array (last argument)
dc = hmrOD2Conc(y_reg, SD3D, [6 6] );

dc = dc*1e6; %Homer works in Molar by default, we use uMolar.

%% Real-Time Lie Detection

% Configuration Parameters
timepoints_per_chunk = 10;   % Collect 10 timepoints at a time
wait_between_chunks = 0.1;   % Small wait between chunks (seconds)
block_pre_stimulus = 5;      % Timepoints before stimulus marker
block_post_stimulus = 55;    % Timepoints after stimulus marker
outputDir = 'realtime_blocks'; % Directory to save processed blocks

if ~exist(outputDir, 'dir')
    mkdir(outputDir);
end

% Confirm the dc dimensions
fprintf('Size of dc: [%d, %d, %d]\n', size(dc));

% Get source-detector distances
dists = DOTHUB_getSDdists(SD3D);

% Process stim markers to ensure we have clean condition markers
fprintf('Finding condition markers...\n');
truth_markers = find(nirs.s(:, 1) == 1);
lie_markers = find(nirs.s(:, 2) == 1);
fprintf('Found %d truth markers and %d lie markers\n', length(truth_markers), length(lie_markers));

% Set up visualization
figure('Name', 'Real-Time Lie Detection Simulation', 'Position', [100, 100, 1200, 800]);

% Plot for showing data stream
subplot(2,1,1);
streamPlot = plot(1:100, zeros(100, 1), 'k-', 'LineWidth', 1.5);
hold on;
markerLine = plot([0 0], [-5 5], 'r--', 'LineWidth', 2);
set(markerLine, 'Visible', 'off');
title('Real-Time Data Stream');
xlabel('Timepoint'); ylabel('HbO Concentration (μM)');
ylim([-5 5]);

% Plot for extracted block
subplot(2,1,2);
blockPlot = plot(-block_pre_stimulus:block_post_stimulus, ...
                 zeros(block_pre_stimulus+block_post_stimulus+1, 1), 'g-', 'LineWidth', 2);
title('Extracted Condition Block');
xlabel('Time relative to marker (s)'); ylabel('HbO Concentration (μM)');
ylim([-5 5]);

% Initialize collection variables
current_time = 1;
blocks_extracted = 0;
processed_markers = [];

% Create a waitbar
waitbarHandle = waitbar(0, 'Simulating real-time data collection...');

% Main simulation loop
while current_time < size(dc, 1) && blocks_extracted < 10
    % Update progress
    progress_pct = min(1, current_time / size(dc, 1));
    waitbar(progress_pct, waitbarHandle, ...
           sprintf('Collecting data: %.1f%% complete, %d blocks extracted', progress_pct*100, blocks_extracted));
    
    % Collect the next chunk of data
    end_time = min(current_time + timepoints_per_chunk - 1, size(dc, 1));
    
    % Update stream plot (show most recent 100 points)
    display_start = max(1, current_time - 90);
    display_end = end_time;
    display_range = display_start:display_end;
    
    % Only update if we have data to display
    if ~isempty(display_range)
        % Display first channel's HbO data (from first chromophore dimension)
        set(streamPlot, 'XData', 1:length(display_range), 'YData', dc(display_range, 1, 1));
    end
    
    % Check if we have any markers in this chunk
    current_markers = [];
    for i = 1:length(truth_markers)
        if truth_markers(i) >= current_time && truth_markers(i) <= end_time
            current_markers = [current_markers; truth_markers(i) 1]; % [time, condition_type]
        end
    end
    
    for i = 1:length(lie_markers)
        if lie_markers(i) >= current_time && lie_markers(i) <= end_time
            current_markers = [current_markers; lie_markers(i) 2]; % [time, condition_type]
        end
    end
    
    % Process any markers found
    for i = 1:size(current_markers, 1)
        marker_time = current_markers(i, 1);
        condition_type = current_markers(i, 2);
        
        % Skip if we've already processed this marker
        if ismember(marker_time, processed_markers)
            continue;
        end
        
        % Highlight the marker in the plot
        set(markerLine, 'Visible', 'on');
        marker_display_position = find(display_range == marker_time);
        if ~isempty(marker_display_position)
            set(markerLine, 'XData', [marker_display_position marker_display_position]);
        end
        drawnow;
        
        % Check if we have enough data to extract a block
        if marker_time - block_pre_stimulus >= 1 && ...
           marker_time + block_post_stimulus <= size(dc, 1)
            
            % We have enough data - extract the block with direct slicing
            block_start = marker_time - block_pre_stimulus;
            block_end = marker_time + block_post_stimulus;
            
            % SIMPLIFIED: Direct slice of the dc array
            data = dc(block_start:block_end, :, :);
            
            % Update the extracted block plot
            time_axis = -block_pre_stimulus:block_post_stimulus;
            set(blockPlot, 'XData', time_axis, 'YData', data(:, 1, 1));
            xlim([time_axis(1) time_axis(end)]);
            
            % Prepare variables for saving
            measListActExport = SD3D.MeasListAct(1:size(dc, 3));
            
            % Increment block count
            blocks_extracted = blocks_extracted + 1;
            
            % Save block to disk - using proper MATLAB if-else
            if condition_type == 1
                condition_label = 'truth';
            else
                condition_label = 'lie';
            end
            
            outputFile = fullfile(outputDir, sprintf('block_%02d_%s.mat', blocks_extracted, condition_label));
            save(outputFile, 'data', 'measListActExport', 'dists');
            
            fprintf('Extracted block %d (%s) at time %.2f seconds\n', blocks_extracted, condition_label, nirs.t(marker_time));
            
            % Add to processed markers
            processed_markers = [processed_markers; marker_time];
            
            % Pause to allow visualization of the extracted block
            pause(0.5);
        else
            fprintf('Marker detected at %.2f seconds, but not enough data to extract complete block\n', nirs.t(marker_time));
        end
    end
    
    % Hide marker line after processing
    set(markerLine, 'Visible', 'off');
    
    % Move to next chunk
    current_time = end_time + 1;
    
    % Simulate processing delay
    pause(wait_between_chunks);
    drawnow;
end

close(waitbarHandle);

% Create a metadata file with information needed by Python
metadata.blockSize = block_pre_stimulus + block_post_stimulus + 1;
metadata.totalBlocks = blocks_extracted;
metadata.numChannels = size(dc, 3);
metadata.samplingRate = 1/(nirs.t(2)-nirs.t(1));
metadata.distanceRange = SDrange;

save(fullfile(outputDir, 'metadata.mat'), 'metadata');

fprintf('\nReal-time simulation complete:\n');
fprintf('- Collected data in chunks of %d timepoints\n', timepoints_per_chunk);
fprintf('- Extracted %d blocks aligned to condition markers\n', blocks_extracted);
fprintf('- Each block contains %d timepoints (%d before to %d after the marker)\n', block_pre_stimulus + block_post_stimulus + 1, block_pre_stimulus, block_post_stimulus);
fprintf('- Blocks saved to %s\n', outputDir);