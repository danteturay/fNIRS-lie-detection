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
% 
%% Specify paths and data conversion

% This path should address the DOTHUB-toolbox folder where the MNI Atlas is
% located
if ispc % This is the path that points out to the location of the data example in DOT-HUB toolbox
    origMeshFileName = '/Users/danteturay/Documents/MATLAB/DOT-HUB_toolbox-master/ExampleMeshes/AdultMNI152.mshs';
else
    origMeshFileName = '/Users/ernestoeliasvidalrosas/Documents/GitHub/DOT-HUB_toolbox/ExampleMeshes/AdultMNI152.mshs';
end
pathfile = ['participant6/data',filesep];
FileName = 'participant6';  % .LUFR file

nirsFileName = [pathfile,FileName,'.nirs'];
if exist(nirsFileName,'file')==2
    nirs = load(nirsFileName,'-mat');
else
    
  % Set file names required to convert from .LUFR to .NIRS
    lufrFileName = [pathfile,FileName,'.lufr'];

  % Extract data
    data = LumoData(lufrFileName);   

  % Generate nirs file
    nirs = data.write_NIRS(nirsFileName, 'sd_style', 'flat');

end
% DOTHUB_dataQualityCheck(nirsFileName);

% -------------------------Data BEFORE resampling--------------------------
figure('color','w','units','normalized','position',[0 0 1 1]);
plot(nirs.t,nirs.d,'linewidth',1),hold on,Ylim = get(gca,'Ylim');xlim(nirs.t([1 end]))
stem(nirs.t,Ylim(2)*nirs.s,'linewidth',2),xlim(nirs.t([1 end])),ylim([0 Ylim(2)])
xlabel('Time (s)'),ylabel('Intensity'),set(gca,'fontsize',16)
title("Data before resampling")

% -------------------------Fix event marks-------------------------
% In Simon's data, the nirs.s variable recorded 13 events. However, there
% should be only 4 marks, indicating the start of the 2 conditions (2 makrs per condition)
figure
for i=1:size(nirs.s,2)
    plot(nirs.t,nirs.s(:,i),'color',rand(1,3)),hold on
end
legend
% After exploring the graph, the valid event marks are:
%   -> 2nd column in nirs.s 
%          -> the 1st mark corresponding to condition 1, block 1
%          -> the 7th and and 10th marks corresponding to condition 2, 
%             blocks 1 and 2 respectively
%   -> 13th column in nirs.s corresponding to condition 1, block 2

% Valid marks
nirs.s_invalid = nirs.s;
index = find(nirs.s(:,1)==1);
%trues = index([1 7 11 13 19]);
%lies = index([3 5 9 15 17]);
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
t = (t(:)); % Ensure t is a column vector (remove round at for heartrate) 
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
clear t d s s* t_* f* p* d_0 i0 Nz % clear variables

% -------------------------Data AFTER resampling--------------------------
figure('color','w','units','normalized','position',[0 0 1 1]);
plot(nirs.t,nirs.d,'linewidth',1),hold on,Ylim = get(gca,'Ylim');xlim(nirs.t([1 end]))
stem(nirs.t,Ylim(2)*nirs.s,'linewidth',2),xlim(nirs.t([1 end])),ylim([0 Ylim(2)])
xlabel('Time (s)'),ylabel('Intensity'),set(gca,'fontsize',16)
title("Data after resampling")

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

% dod10hz = hmrIntensity2OD(nirs.d_old);
% 
% % Correct for "inf" in dod (if any)
% for i = 1 : size(dod10hz,2)
%    ind  = find(isinf(dod10hz(:,i)));
%    indc = find(~isinf(dod10hz(:,i)));
%    for j=1:length(ind)
%        dod10hz(ind,i) = interp1(indc,dod10hz(indc,i),ind(j));
%    end
% end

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
t_strt = 165; % Start point
t_fnsh = 195; % Final point
[~,i] = min(abs(nirs.t - t_strt) );
[~,j] = min(abs(nirs.t - t_fnsh) );
dvec = i:j;

tIncMan = ones(size(nirs.d,1),1); % Data manually excluded(=0)/included(=1)
dRange = [0 5];  % Exclusion range
SNRthresh = 12.5;   % Exclusion threshold:  mean(d)/std(d) < SNRthresh 
                    % SNR = 12.5 means that channels with a coefficient of
                    % variation (CV) larger than CV = 1/12.5 = 8 % will be
                    % discarded.
SDrange = [0 60];   % Valid SD distances. Used in paper: [0 50]mm
reset = 0;          % Previusly prune channels are re-consider

SD3D = enPruneChannels(nirs.d(dvec,:),nirs.SD3D,tIncMan(dvec,:),dRange,SNRthresh,SDrange,reset); 

% % %% Wavelet motion correction artefact (dod) (OPTIONAL)
% % % UNCOMMENT if your data is visibly corrupted by motion artifacts
% figure,plot(nirs.t,dod)
% iqr = 1.5; % Higher value deletes fewer coefficients.
% dod = hmrMotionCorrectWavelet(dod,SD3D,iqr);
% 
% %dod10hzW = hmrMotionCorrectWavelet(dod10hz,SD3D,iqr)
% figure,plot(nirs.t,dod)

% %% Resampling with 10hz wavelet
% 
% ss = sum(nirs.s,1);
% stim_tims = zeros(max(ss),size(nirs.s,2));
% for i = 1:size(nirs.s,2)
%     tmp = nirs.t(find(nirs.s(:,i)));
%     stim_tims(1:length(tmp),i) = tmp ;
% end
% fin = 1/(nirs.t(2)-nirs.t(1));
% fout = 1;
% t_end = nirs.t(end);
% t_mpn = -1/fin:-1/fin:-20;
% t_mpp = (t_end+1/fin):1/fin:(t_end+20);
% Nz = length(t_mpn);
% paddn = repmat(dod10hzW(1,:),Nz,1);
% paddp = repmat(dod10hzW(end,:),Nz,1);
% t_0 = [t_mpn(:); nirs.t ;t_mpp(:)];
% d_0 = [paddn; dod10hzW ;paddp];
% [d,t] = resample(double(d_0),double(t_0)',fout);
% d = interp1(t,d,round(t));
% t = (t(:)); % Ensure t is a column vector (remove round at for heartrate) 
% [~,i0] = min(abs(t));
% [~,iend] = min(abs(t-t_end));
% dod = d(i0:iend,:);
% t = t(i0:iend);
% s = zeros(length(t),size(nirs.s,2));
% for i = 1:size(s,2)
%     stim = stim_tims(stim_tims(:,i)>0,i);
%     for j = 1:length(stim)
%         tmp = stim(j);
%         [~,k] = min(abs(t-tmp));
%         s(k,i) = 1;
%     end
% end
% 
% figure('color','w','units','normalized','position',[0 0 1 1]);
% plot(nirs.t,dod10hzW,'linewidth',1),hold on,Ylim = get(gca,'Ylim');xlim(nirs.t([1 end]))
% stem(nirs.t,Ylim(2)*nirs.s,'linewidth',2),xlim(nirs.t([1 end])),ylim([0 Ylim(2)])
% xlabel('Time (s)'),ylabel('Intensity'),set(gca,'fontsize',16)
% title("Data after resampling and wavelet")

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
  AMPthresh =  0.3; % Signal > AMPthresh => artefact.
                    % Typical values[0.01 0.3] ODs

tIncMan = ones(length(nirs.t),1);% Data manually excluded(0) or included(1)

tInc = hmrMotionArtifact(dod, nirs.t, SD3D, tIncMan, tMotion, tMask, STDEVthresh, AMPthresh);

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

%Force MeasListAct to be the same across wavelengths
SD3D = DOTHUB_balanceMeasListAct(SD3D);

%Set SD2D
 SD2D = nirs.SD; 
 SD2D.MeasListAct = SD3D.MeasListAct;

%%  Bandpass filter, short-separation channel regression, block-averaging
hpf = 0.01; % High pass filter... nural: 0.01 heartrate: 1 respiration: 0.2
lpf = 0.20; % Low pass filter...nural: 0.20 heartrate: 1.6 respiration: 0.3

dod_neural = hmrBandpassFilt(dod,nirs.t, hpf, lpf );

% %% Heart rate
% 
% hpf = 0.7
% lpf = 2.5
% 
% dod_heartrate = hmrBandpassFilt(dod,nirs.t, hpf, lpf );
% 
% %% Respiration
% 
% hpf = 0.2
% lpf = 0.3
% 
% dod_respiration = hmrBandpassFilt(dod,nirs.t, hpf, lpf );

%% Regress short channels
y_reg = DOTHUB_hmrSSRegressionByChannel(dod_neural, SD3D, 15, 4); % Global regression used for lowdensity array (last argument)
dc = hmrOD2Conc(y_reg, SD3D, [6 6] );

dc = dc*1e6; %Homer works in Molar by default, we use uMolar.

% Block averaging (Rotation case)
[dcAvg,dcAvgStd,  tHRF   , nTrialsBA, ysum2BA, yTrialsBA] = hmrBlockAvg(dc , s, nirs.t, trange);

ycond1 = yTrialsBA(1).yblk

%Convert back to dod for reconstruction
dodRecon = DOTHUB_hmrConc2OD(dcAvg/1e6,SD3D,[6 6]); %Note converting back to Molar units here for Homer function
tDOD = tHRF;

% Use code snippet from DOTHUB_writePREPRO to define contents of logs:
[pathstr, name, ~] = fileparts(nirsFileName);
ds = datestr(now,'yyyymmDDHHMMSS');
preproFileName = fullfile(pathstr,[name '_.prepro']);
logData(1,:) = {'Created on: '; ds};
logData(2,:) = {'Derived from data: ', nirsFileName};
logData(3,:) = {'Pre-processed using:', mfilename('fullpath')};
[prepro, preproFileName] = DOTHUB_writePREPRO(preproFileName,logData,dodRecon,tDOD,SD3D,s,dcAvg,dcAvgStd,tHRF,nirs.CondNames,SD2D);

%% Plot prepro HRF results as array map if desired. Make sure you parse the 2D version of the array.
conditionToPlot = 1;
y1 = squeeze(prepro.dcAvg(:,:,:,1));
y2 = squeeze(prepro.dcAvg(:,:,:,2));
y = squeeze(prepro.dcAvg(:,:,:,conditionToPlot)); %Crop out chosen condition to plot
% Plotting true condition
figure
hFig = DOTHUB_LUMOplotArray(y1,prepro.tHRF,prepro.SD2D,[-1 1],   [25 35]   ,[1  0.3]    ,''        ,12     ,1);
set(hFig,'color','w','units','normalized','position',[0.1 0.1 0.9 0.4]);
% Plotting lie condition
figure
hFig = DOTHUB_LUMOplotArray(y2,prepro.tHRF,prepro.SD2D,[-1 1],   [25 35]   ,[1  0.3]    ,''        ,12     ,1);
set(hFig,'color','w','units','normalized','position',[0.1 0.1 0.9 0.4]);

save('exported_data.mat', 'y1', 'y2', 'SD3D')

% %% Register chosen mesh to subject SD3D and create rmap
% [rmap, rmapFileName] = DOTHUB_meshRegistration(nirsFileName, '/Users/danteturay/Documents/MATLAB/DOT-HUB_toolbox-master/ExampleMeshes/AdultMNI152.mshs');
% figure;
% DOTHUB_plotRMAP(rmap)
% 
% %% Calculate Jacobian 
% basis = [30 30 30];
% %[jac, jacFileName] = DOTHUB_makeToastJacobian(rmapFileName,basis);
% 
% jacFileName = '/Users/danteturay/Documents/MATLAB/ErnestoTest/data/subject_all.jac';
% jac = load(jacFileName,'-mat');
% 
% %% Invert Jacobian
% % Note that you can either separately calculate the inverse, or just run
% % DOTHUB_reconstruction, which will then call the inversion itself
% [invjac, invjacFileName] = DOTHUB_invertJacobian(jacFileName,preproFileName,'saveFlag',false,'reconMethod','standard','hyperParameter',0.01);
% 
% %% Reconstruction
% %Reconstruct
% [dotimg, dotimgFileName] = DOTHUB_reconstruction(preproFileName,[],invjac,rmapFileName,'saveVolumeImages',true);
% 
% %% Plot reconstruction at different time points
% timeRange = [10 15]; %seconds post-onset
% fs = length(dotimg.tImg)./DOTHUB_range(dotimg.tImg);
% frameRange = round((timeRange + abs(min(dotimg.tImg))).*fs);
% frames = frameRange(1):frameRange(2);
% DOTHUB_plotSurfaceDOTIMG(dotimg,origMeshFileName,frames,'condition',1,'view',[0 90]);
% figure,DOTHUB_plotSurfaceDOTIMG(dotimg,origMeshFileName,frames,'condition',8,'view',[0 0]);
% figure,DOTHUB_plotSurfaceDOTIMG(dotimg,origMeshFileName,frames,'condition',8,'view',[0 0]);
% DOTHUB_plotVolumeDOTIMG(dotimg,origMeshFileName,frames);
% 
% %% Low-level plotting (Optional)
% load('greyJet.mat');            % Load colormap for colorbar
% t_sel = [0 10 20 30 40 50];   % Time plots to plot
% index_cond = [1 2];             % Conditions to plot
% 
% % Find maximum HbO changes for each condition
% M = 0.9*[max(max(dotimg.hbo.gm(:,:,1))) max(max(dotimg.hbo.gm(:,:,2)))];
% 
% % Plot reconstructions at selected time points
% h=figure;set(h,'color','w','units','normalized','position',[0 0 1 1]);
% tt = tiledlayout(2,length(t_sel));
% ay = [0.59 0.1];
% Cond = {'Condition 1 (Figurative images)','Condition 2 (Abstract images)'};
% for i = index_cond
%     for j = 1:length(t_sel)
%         [~,k]=min(abs(dotimg.tImg-t_sel(j)));
%         image = dotimg.hbo.gm(k,:,i);
%         nexttile
%         hso=trisurf( rmap.gmSurfaceMesh.face(:,1:3),rmap.gmSurfaceMesh.node(:,1),rmap.gmSurfaceMesh.node(:,2), rmap.gmSurfaceMesh.node(:,3),image,'facecolor','interp','edgealpha',0.05);hold on
%         set(hso,'diffusestrength',0.9,'specularstrength',.1,'ambientstrength',.35);
%         set(hso,'Facelighting','phong');
%         light('Position',[0 -1 0],'Style','infinite');
%         light('Position',[0  1 0],'Style','infinite');
%         light('Position',[1 0 1],'Style','infinite');
%         light('Position',[-1 0 1],'Style','infinite');
%         axis equal;axis off;colormap(greyJet);
%         climits = caxis;    
%         limit = M(i); 
%         caxis([-limit limit]);
%         view(-180,0)
%         if j==4 && i==1
%             ht= title({Cond{i};['t = ',num2str(t_sel(j)),' s']});
%         elseif j==4 && i==2
%             ht= title(Cond{i});
%         elseif i==1
%             ht= title(['t = ',num2str(t_sel(j)),' s']);
%         end
%         set(ht,'fontsize',13),
%     end  
% end
% tt.TileSpacing = 'compact';
% tt.Padding = 'compact';
% 
% % Plot individual colorbars for each condition
% for i = index_cond
%     [xx,yy] = meshgrid([0 1],linspace(-M(i),M(i),100));
%     ax=axes('position',[0.955 ay(i) 0.01 0.35]);%[0.96 0.32 0.01 0.35]);
%     hs=surf(xx,yy,yy);set(hs,'edgecolor','none','facecolor','interp'),view(2),axis tight
%     set(gca,'XTickLabel',[],'YAxisLocation','right','fontsize',16)
%     title('\muM');  
% end
% print('Recon_DementiaProject','-dpng')
