function [summary,perSeed] = RUN_DEMO()
% Click Run to fit the five Table II tasks or resume from the last saved seed.
root = fileparts(mfilename('fullpath'));
plan = jsondecode(fileread(fullfile(root,'settings','parameters.json')));
out = fullfile(root,'results');
cache = fullfile(out,'checkpoints');
if ~isfolder(cache), mkdir(cache); end
state = rng;
threads = maxNumCompThreads(4);
restoreRng = onCleanup(@() rng(state));
restoreThreads = onCleanup(@() maxNumCompThreads(threads));
code = fileHash([mfilename('fullpath') '.m']);
records = cell(50,8);
for i = 1:numel(plan)
    task = plan(i);
    file = fullfile(root,task.file);
    assert(strcmp(fileHash(file),task.sha256),'Input changed: %s',task.name);
    raw = load(file);
    signature = [code task.sha256 version];
    for j = 1:numel(task.runs)
        job = task.runs(j);
        row = (i-1)*10+j;
        fprintf('[%02d/50] %-8s seed %02d  ',row,task.name,job.seed);
        [train,val,test] = splitTarget(raw.Y_test,job.seed);
        assert(strcmp(digest(int64([train;val;test])),job.split_sha256),'Split mismatch.');
        checkpoint = fullfile(cache,sprintf('%s_seed%02d.mat',task.name,job.seed));
        run = struct('signature','');
        if isfile(checkpoint), saved = load(checkpoint,'run'); run = saved.run; end
        if ~strcmp(run.signature,signature) || ~isequal(run.job,job)
            X = raw.X_test;
            S = raw.X_train_A;
            if task.gas
                fit = [vertcat(S{:}); X(train,:)];
                mu = mean(fit,1);
                sigma = std(fit,0,1);
                sigma(sigma<eps) = 1;
                S{1} = (S{1}-mu)./sigma;
                X = (X-mu)./sigma;
            end
            start = tic;
            prediction = ensemble(S,raw.Y_train_A,X(train,:),double(raw.Y_test(train)), ...
                X([val;test],:),job.parameters);
            seconds = toc(start);
            run = struct('signature',signature,'job',job,'train',train,'validation',val, ...
                'test',test,'prediction',prediction,'seconds',seconds);
            save([checkpoint '.tmp.mat'],'run');
            movefile([checkpoint '.tmp.mat'],checkpoint,'f');
        end
        correct = run.prediction == double(raw.Y_test([val;test]));
        nv = numel(val);
        hits = nnz(correct(nv+1:end));
        records(row,:) = {task.name,job.seed,numel(train),nv,numel(test),nnz(correct(1:nv)),hits,run.seconds};
        fprintf('test %.2f%%   %.2f s\n',100*hits/numel(test),run.seconds);
    end
end
[summary,perSeed] = report(records,root,out);
disp(summary)
end

function [train,val,test] = splitTarget(y,seed)
rng(seed,'twister');
train = []; val = []; test = [];
for label = unique(y)'
    ids = find(y==label);
    n = numel(ids);
    ids = ids(randperm(n));
    a = floor(0.1*n);
    b = a+floor(0.7*n);
    train = [train; ids(1:a)]; %#ok<AGROW>
    val = [val; ids(a+1:b)]; %#ok<AGROW>
    test = [test; ids(b+1:end)]; %#ok<AGROW>
end
end

function prediction = ensemble(S,L,X,y,Z,p)
% Binary tasks use one score. B62B9 uses six one-vs-rest scores.
q = numel(y);
classes = numel(p.rounds);
binary = classes==1;
scores = zeros(size(Z,1),classes);
for c = 1:classes
    target = y;
    if ~binary, target = 2*(y==c)-1; end
    beta = zeros(1,p.rounds(c));
    for h = 1:p.rounds(c)
        best = 0.5;
        contribution = zeros(size(Z,1),1);
        for i = 1:numel(S)
            % Binary and multiclass runs draw their predicate at different points.
            if ~binary, kind = randi(10); end
            labels = double(L{i});
            rows = [];
            for label = unique(labels)'
                ids = find(labels==label);
                k = floor(p.RD(c)*numel(ids));
                rows = [rows; ids(randperm(numel(ids),k))]; %#ok<AGROW>
            end
            boot = randi(q,q,1);
            if binary
                weights = rand(1,q);
                kind = randi(10);
            else
                weights = rand(q,1);
            end
            fit = boot(randsample(q,floor(q/2),true,weights));
            C = 2^randi([-8,8]); % Draw even when the selected predicate does not use C.
            U = X(fit,:);
            v = target(fit);
            [P,phi] = predicate(kind,U,v,S{i}(rows,:),labels(rows),C,binary);
            K = U*U';
            I = eye(numel(v));
            Q = (1-p.p3(c))*I+p.p3(c)*P;
            % Preserve the Table II linear solver and multiplication order.
            R = inv(Q*K+2^p.regular_exponent(c)*I)*Q; %#ok<MINV>
            one = ones(numel(v),1);
            a = R*v;
            b = R*one;
            bias = (one'*Q*(v-K*a))/(one'*Q*one-one'*Q*K*b);
            alpha = a-bias*b;
            score = @(W) (alpha'*(W*U')')'+bias;
            % Algorithm 1, line 10. Use binary indicators for both labels.
            err = mean((score(X(boot,:))>=0.5) ~= (target(boot)==1));
            if err==0, err = 0.001; end
            if err>=best, continue; end
            best = err;
            beta(h) = 1-best/(1-best);
            contribution = beta(h)*score(Z);
            if binary
                fitted = double((alpha'*K)'+bias>=0.5);
                observed = sum(phi'*v);
                if abs(sum(phi'*fitted)-observed)/observed>0.5
                    contribution(:) = 0;
                end
            end
        end
        scores(:,c) = scores(:,c)+contribution;
    end
end
assert(all(isfinite(scores),'all'),'Nonfinite ensemble scores.');
if binary
    assert(sum(beta)>0,'No accepted learner.');
    prediction = double(scores./sum(beta)>=0.5);
else
    [~,prediction] = max(scores,[],2);
end
end

function [P,phi] = predicate(kind,X,y,S,labels,C,binary)
n = size(X,1);
switch kind
    case 1
        phi = ones(n,1);
    case 2
        phi = zeros(n,1);
    case {3,4} % Source decision values or predicted labels
        if binary
            model = LIB_train(labels,S,sprintf('-t 0 -c %f -q',C));
            [pred,~,dv] = LIB_predict(ones(n,1),X,model,'-q');
        else
            model = lintrain(labels,sparse(S),'-q');
            [pred,~,dv] = linpredict(y,sparse(X),model,'-q');
        end
        if kind==3, phi = dv; else, phi = pred; end
    case 5 % Feature indices from the original source SVM
        labels(labels==0) = -1;
        model = LIB_train(labels,S,'-t 0 -c 1 -q');
        w = model.SVs'*model.sv_coef;
        phi = X(:,max(abs(w'))~=0);
    case {6,7} % Kernel or input features
        if kind==6, phi = X*S'; else, phi = X; end
        P = zeros(n);
        for j = 1:size(phi,2)
            P = P+phi(:,j)*phi(:,j)';
        end
        P = P/size(phi,2);
        return
    case 8 % Second-order predicate
        phi = X*X';
        P = zeros(n);
        for i = 1:n
            for j = i:n
                P = P+phi(:,i).*phi(:,j);
            end
        end
        P = P/n;
        return
    case 9 % The binary SI check uses an independent draw.
        phi = X(:,randi(size(X,2)));
        P = phi*phi';
        if binary, phi = X(:,randi(size(X,2))); end
        return
    case 10
        G = X*X';
        i = randi(n); j = randi(n);
        P = G(:,i)*G(:,j)';
        phi = [];
        if binary, phi = G(:,randi(n))+G(:,randi(n)); end
        return
end
P = phi*phi';
end

function [summary,t] = report(records,root,out)
t = cell2table(records,'VariableNames',{'Task','Seed','TrainN','ValidationN','TestN', ...
    'ValidationCorrect','TestCorrect','Seconds'});
t.Task = string(t.Task);
t.ValidationAC_pct = 100*t.ValidationCorrect./t.ValidationN;
t.TestAC_pct = 100*t.TestCorrect./t.TestN;
ref = readtable(fullfile(root,'settings','reference.csv'),'TextType','string');
assert(isequal(t.Task,ref.Task) && isequal(t.Seed,ref.Seed));
t.SameTestCount = t.TestCorrect==ref.TestCorrect;
t.SameValidationCount = t.ValidationCorrect==ref.ValidationCorrect;
scores = reshape(t.TestAC_pct,10,[]);
avg = mean(scores)';
sd = std(scores)';
summary = table(t.Task(1:10:end),string(compose('%.2f +/- %.2f',avg,sd)),avg,sd, ...
    mean(reshape(t.Seconds,10,[]))',sum(reshape(t.SameTestCount,10,[]))', ...
    'VariableNames',{'Task','SETrLUSI_AC_pct','Mean_pct','Std_pct','MeanSeconds','MatchedSeeds'});
file = fullfile(out,'Table_II_SETrLUSI.xlsx');
writetable(summary,file,'Sheet','Summary','UseExcel',false);
writetable(t,file,'Sheet','PerSeed','UseExcel',false);
end

function hash = fileHash(file)
fid = fopen(file,'rb');
closeFile = onCleanup(@() fclose(fid));
hash = digest(fread(fid,Inf,'*uint8'));
end

function hash = digest(bytes)
md = java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(bytes(:),'int8'));
hash = lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[]));
end
