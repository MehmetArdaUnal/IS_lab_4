function pozymiai = pozymiai_raidems_atpazinti(~, pvz_eiluciu_sk)


pavadinimas = 'Train_image_3.jpg';


%% Read image
V = imread(pavadinimas); 
figure, imshow(V);

%% Convert to grayscale 

    V_pustonis = rgb2gray(V);


%% Convert to binary image

V_dvejetainis = V_pustonis < 128;  % basit eşikleme

figure, imshow(V_dvejetainis), title('Binary image');

%% Edge detection
V_konturais = edge(V_dvejetainis);
figure, imshow(V_konturais), title('Edges');

%% Fill contours
se = strel('square',7);
V_uzpildyti = imdilate(V_konturais, se);
V_vientisi = imfill(V_uzpildyti,'holes');
figure, imshow(V_vientisi), title('Filled objects');

%% Label objects
[O_suzymeti, Skaicius] = bwlabel(V_vientisi);

%% Get object properties
O_pozymiai = regionprops(O_suzymeti, 'BoundingBox', 'Centroid');

%% Bounding boxes
O_ribos = reshape([O_pozymiai.BoundingBox], 4, Skaicius);

%% Centroids
O_centras = reshape([O_pozymiai.Centroid], 2, Skaicius)';
O_centras(:,3) = 1:Skaicius;

%% Sort objects (top-to-bottom, left-to-right)
%% Sort objects (top-to-bottom, left-to-right)
O_centras = sortrows(O_centras, 2);  % top to bottom
raidziu_sk = floor(Skaicius / pvz_eiluciu_sk);

for k = 1:pvz_eiluciu_sk
    idx_start = (k-1)*raidziu_sk + 1;
    idx_end = min(k*raidziu_sk, Skaicius);
    idx = idx_start : idx_end;
    O_centras(idx,:) = sortrows(O_centras(idx,:), 1); % left to right
end

%% Crop symbols
objektai = cell(1, Skaicius);
for k = 1:Skaicius
    objektai{k} = imcrop(V_dvejetainis, O_ribos(:, O_centras(k,3)));
end

%% Remove white margins
for k = 1:Skaicius
    V_fragmentas = objektai{k};

    % Remove empty columns
    stulp = sum(V_fragmentas,1);
    V_fragmentas(:, stulp == size(V_fragmentas,1)) = [];

    % Remove empty rows
    eil = sum(V_fragmentas,2);
    V_fragmentas(eil == size(V_fragmentas,2), :) = [];

    objektai{k} = V_fragmentas;
end

%% Feature extraction (70x50 → 35 features)
pozymiai = cell(1, Skaicius);

for k = 1:Skaicius
    V_fragmentas = imresize(objektai{k}, [70 50]);

    Vid_sviesumas = zeros(35,1);
    idx = 1;

    for m = 1:7
        for n = 1:5
            block = V_fragmentas((m-1)*10+1:m*10, (n-1)*10+1:n*10);
            Vid_sviesumas(idx) = sum(block(:));
            idx = idx + 1;
        end
    end

    % Normalize to [0,1]
    Vid_sviesumas = (100 - Vid_sviesumas) / 100;

    pozymiai{k} = Vid_sviesumas;
end
end
