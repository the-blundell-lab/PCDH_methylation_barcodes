import json
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
import networkx as nx
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import networkx as nx
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from collections import Counter
import random
import colorsys
import pickle as pkl
import tqdm 
import os 

def arr_entropy(arr):
    normalised_arr = np.array(arr)/sum(arr)
    return -np.nansum(np.log(normalised_arr)*normalised_arr)

# Import Akemi's json files to a pandas df. This is almost entirely depricated 
def import_nicely(filename:str,chromosome:str,region_start:int,region_end:int)->dict:
    epiallele_dict = pd.read_json(filename)
    epiallele_dict = epiallele_dict.transpose()
    epiallele_dict = epiallele_dict.rename(columns={"elocus_coor":"elocus_coordinates","elocus_cov":"elocus_coverage","epi_patt_fq":"pattern_frequency"})
    epiallele_dict["location"] = epiallele_dict.index
    epiallele_dict= epiallele_dict[epiallele_dict["location"].str.contains(chromosome)]
    epiallele_dict["int_loc"] = epiallele_dict.apply(lambda x: get_int_loc(x["location"]),axis=1)
    epiallele_dict = epiallele_dict[epiallele_dict["int_loc"].between(region_start,region_end)]
    epiallele_dict["entropy"] = epiallele_dict.apply(lambda x: arr_entropy(x["pattern_frequency"]),axis=1)
    return epiallele_dict

# Get the entropy of a list of reads
def entropy(reads:list) -> float:
    tuple_reads = list(set([tuple(x) for x in reads]))
    counts = []
    for barcode in tuple_reads:
        counts.append(len([x for x in tuple_reads if x==barcode]))
    counts = np.array(counts)/np.sum(counts)
    log_counts = np.log(counts)
    log_counts[np.isneginf(log_counts)] = 0 #p*ln(p) is zero if p=0, but log gives -inf and then multiplying by 0 gives nan
    return -np.inner(counts,log_counts)


def get_int_loc(string):
    try:
        return int(string.split("_")[1])
    except:
        return np.nan


# Returns an array smoothed over the 
def smoothing_func(array: list,parameter: int) -> np.ndarray:
    outs = []
    if parameter==0: #Occasionally it's useful to have a no-averaging options which just returns the array
        return np.array(array)
    for i in range(0,len(array)-parameter-1): #Calculate a new array by averaging symmetrically around each point, ignoring nan values
        bottom_index = int(i-np.floor(parameter/2))
        top_index = int(i+np.floor(parameter/2))
        arr = array[bottom_index:top_index]
        outs.append(np.nanmean(arr))
    return np.array(outs)



# ------ PLOTTING FUNCTIONS ------

def purple_green_pileup_nogaps(read_patterns:list,centroid_1:list,centroid_2:list,max_dist:int,horizontal_width:float = 0.99,to_reorder_reads = True,height=1.01):
    if isinstance(read_patterns,dict):
        raise ValueError("purple_green_pileup takes a list of reads, not a dict as input (but annoyingly doesn't raise an error and plots something else instead.)")
    fig, ax = plt.subplots(figsize=(2,2))  # Swap figsize to handle rotation
    if to_reorder_reads:
        read_patterns = reorder_reads(read_patterns,centroid_1,centroid_2,max_dist) #Reorder reads to show centroid1 at the bottom and centroid2 at the top
    #read_patterns = sorted(read_patterns)
    #read_patterns = sorted(read_patterns)
    ax.set_yticks([])
    ax.set_xlim(left=-0.01,right=1)
    #ax.set_ylim(bottom=-1,top=len(read_patterns))
    ax.set_ylim(bottom=0,top=len(read_patterns)) 
    ax.set_xticks([])
    ax.set_yticks([])
    y_pos = 0 
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_ylim(bottom=0,top=len(read_patterns)) 

    k = len(read_patterns[0])
    for j in range(0,len(read_patterns[0])):
        heights = [] 
        height = 0
        last_val = read_patterns[0][j]
        states = []
        for pattern in read_patterns:
            val = pattern[j]
            if val == last_val:
                height+=1
            else:
                heights.append(height)
                states.append(last_val)
                height = 1
            last_val = val
        heights.append(height)
        states.append(val)
        height = 0 
        y_pos = 0
        color_map = {'0':'#008344','1':"purple","nan":"grey","H1":"red","H2":"blue"}
        for i in range(0,len(heights)):
            ax.fill_between([j/k,j/k+horizontal_width/k],[y_pos,y_pos],[y_pos + heights[i],y_pos + heights[i]],color=color_map[str(states[i])],edgecolor="none")
            y_pos += heights[i]
    for j in range(1,k):
        ax.plot([j/k,j/k],[0,len(read_patterns)],color="grey",zorder=100,linewidth=0.5)


def purple_green_pileup_alternate_ordering_nogaps(reads:list,centroid_1:list,centroid_2:list,max_dist:int,horizontal_width:float = 0.95,height=1.01):
    unique_reads = list(set([tuple(x) for x in reads]))
    unique_reads_1 = []
    unique_reads_2 = []
    for read in unique_reads:
        if hamming(read,centroid_1)<=hamming(read,centroid_2):
            unique_reads_1.append(read)
        else:
            unique_reads_2.append(read)
    rank_by_1 = [hamming(x,centroid_1) for x in unique_reads_1]
    rank_by_2 = [hamming(x,centroid_2) for x in unique_reads_2]
    unique_reads_1 = [x for _, x in sorted(zip(rank_by_1, unique_reads_1), reverse=False)]
    unique_reads_2 = [x for _, x in sorted(zip(rank_by_2, unique_reads_2),reverse=True)]
    all_unique_reads = unique_reads_2 + unique_reads_1
    reordered_reads = []
    for read in all_unique_reads:
        number_of_reads = len([x for x in reads if tuple(x)==read])
        for i in range(number_of_reads):
            reordered_reads.append(read)
    purple_green_pileup_nogaps(reordered_reads,centroid_1,centroid_2,0,to_reorder_reads=False,height=height)


# Function which adds a line of the correct height and pattern for a purple green pileup
def add_line_for_purple_green_pileup(y_start,height,barcode, ax,horizontal_width=0.99):
    color_map = {'0':'#008344','1':"purple","nan":"grey"}
    k = len(barcode)
    for j, bit in enumerate(barcode):
        if bit:
            ax.fill_between([j*1/k,j*1/k+horizontal_width],[y_start,y_start+height]) 
            #ax.add_patch(plt.Rectangle((j*1/k, y_start), horizontal_width/ k, height, color=color_map[str(bit)],edgecolor="purple",linewidth=0.1))
        else:
            ax.add_patch(plt.Rectangle((j*1/k, y_start), horizontal_width/ k, height, color=color_map[str(bit)],edgecolor="#008344",linewidth=0.1))
    #if j<k-1:
        #ax.add_patch(plt.Rectangle(((j+horizontal_width)*1/k, y_start+height/4), (1-horizontal_width)/ k, height/2, color="grey"))
            

def purple_green_pileup(read_patterns:list,centroid_1:list,centroid_2:list,max_dist:int,horizontal_width:float = 0.99,to_reorder_reads = True,height=1.01):
    if isinstance(read_patterns,dict):
        raise ValueError("purple_green_pileup takes a list of reads, not a dict as input (but annoyingly doesn't raise an error and plots something else instead.)")
    fig, ax = plt.subplots(figsize=(2,2))  # Swap figsize to handle rotation
    if to_reorder_reads:
        read_patterns = reorder_reads(read_patterns,centroid_1,centroid_2,max_dist) #Reorder reads to show centroid1 at the bottom and centroid2 at the top
    #read_patterns = sorted(read_patterns)
    #read_patterns = sorted(read_patterns)
    ax.set_yticks([])
    ax.set_xlim(left=-0.01,right=1)
    #ax.set_ylim(bottom=-1,top=len(read_patterns))
    ax.set_ylim(bottom=0,top=len(read_patterns)) 
    ax.set_xticks([])
    ax.set_yticks([])
    y_pos = 0 
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    ax.set_ylim(bottom=0,top=len(read_patterns)) 
    for i, binary_string in enumerate(read_patterns):
        add_line_for_purple_green_pileup(y_start = y_pos,height=height,barcode =  binary_string,ax =  ax,horizontal_width = horizontal_width)
        y_pos+=1
    k = len(binary_string)
    for j in range(1,k):
        ax.plot([j/k,j/k],[0,len(read_patterns)],color="grey",zorder=100,linewidth=0.5)

# Function which adds a line of the correct height and pattern for a purple green pileup
def add_line_for_purple_green_pileup(y_start,height,barcode, ax,horizontal_width=0.99):
    color_map = {'0':'#008344','1':"purple","nan":"grey","h1":"red","h2":"blue"}
    k = len(barcode)
    for j, bit in enumerate(barcode):
        ax.add_patch(plt.Rectangle((j*1/k, y_start), horizontal_width/ k, height, color=color_map[str(bit)],edgecolor="None",linewidth=0))
    #if j<k-1:
        #ax.add_patch(plt.Rectangle(((j+horizontal_width)*1/k, y_start+height/4), (1-horizontal_width)/ k, height/2, color="grey"))
            

def hamming(vec1, vec2):
    hamming = 0 
    for val1,val2 in zip(vec1,vec2):
        if not int(val1) in [0,1] or not int(val2) in [0,1]:
            continue
        hamming = hamming + int(np.abs(val1-val2))
    return hamming

def purple_green_pileup_alternate_ordering(reads:list,centroid_1:list,centroid_2:list,max_dist:int,horizontal_width:float = 0.95,height=1.01):
    unique_reads = list(set([tuple(x) for x in reads]))
    unique_reads_1 = []
    unique_reads_2 = []
    for read in unique_reads:
        if hamming(read,centroid_1)<=hamming(read,centroid_2):
            unique_reads_1.append(read)
        else:
            unique_reads_2.append(read)
    rank_by_1 = [hamming(x,centroid_1) for x in unique_reads_1]
    rank_by_2 = [hamming(x,centroid_2) for x in unique_reads_2]
    unique_reads_1 = [x for _, x in sorted(zip(rank_by_1, unique_reads_1), reverse=False)]
    unique_reads_2 = [x for _, x in sorted(zip(rank_by_2, unique_reads_2),reverse=False)]
    all_unique_reads = unique_reads_2 + unique_reads_1
    reordered_reads = []
    for read in all_unique_reads:
        number_of_reads = len([x for x in reads if tuple(x)==read])
        for i in range(number_of_reads):
            reordered_reads.append(read)
    purple_green_pileup(reordered_reads,centroid_1,centroid_2,0,to_reorder_reads=False,height=height)


# Function to order the reads in a nice way for the pileup
def reorder_reads(reads:list,centroid_1:list,centroid_2:list,max_dist:int)->list:
    very_start = []
    new_reads_start = []
    new_reads_middle = []
    new_reads_end = []
    very_end = []
    for read in reads:
        if hamming_distance(read,centroid_1)==0:
            very_start.append(read)
        elif hamming_distance(read,centroid_2)==0:
            very_end.append(read)
        elif hamming_distance(read,centroid_1)<=max_dist:
            new_reads_start.append(read)
        elif hamming_distance(read,centroid_2)<=max_dist:
            new_reads_end.append(read)
        else:
            new_reads_middle.append(read)
    new_reads_start = sorted(new_reads_start)
    new_reads_middle = sorted(new_reads_middle)
    new_reads_end = sorted(new_reads_end)
    new_reads = very_start + new_reads_start + new_reads_middle + new_reads_end + very_end
    return new_reads

def find_two_centroids_and_vaf(reads:list, max_dist:int)->tuple[float,list,list]:
    if not reads[0][-1] in [0,1]:
        reads = [x[0:-1] for x in reads]
    reads = np.array(reads)
    unique_reads = np.array(list({tuple(x) for x in reads}))
    counts = np.array([np.sum(np.all(reads == p, axis=1)) for p in unique_reads])
    diff = np.abs(unique_reads[:, np.newaxis] - unique_reads[np.newaxis, :])
    dist_mat = np.sum(diff, axis=2)
    score_mat = np.zeros((len(unique_reads), len(unique_reads)))
    for i in range(len(unique_reads)):
        for j in range(i, len(unique_reads)):
            mask = (dist_mat[i] <= max_dist) | (dist_mat[j] <= max_dist)
            score = np.sum(counts[mask])
            score_mat[i, j] = score
            score_mat[j, i] = score 
    centroid_indices = np.unravel_index(np.argmax(score_mat),[len(unique_reads),len(unique_reads)])
    centroid_1 = list(unique_reads[centroid_indices[0]])
    centroid_2 = list(unique_reads[centroid_indices[1]])
    if np.sum(centroid_1)<np.sum(centroid_2): # for consistency, make centroid1 the less-methylated one by default
        centroid_1, centroid_2 = centroid_2, centroid_1
    centroid_1 = [int(x) for x in centroid_1]
    centroid_2 = [int(x) for x in centroid_2]
    return (np.max(score_mat)/len(reads)),centroid_1,centroid_2

            
def get_top_two_stat(reads:list)->float:
    reads = np.array(reads)
    unique_reads = np.array(list({tuple(x) for x in reads}))
    counts = np.array([np.sum(np.all(reads == p, axis=1)) for p in unique_reads])
    sorted_counts = sorted(counts,reverse=True)
    return sum(sorted_counts[0:2])/sum(sorted_counts)

def hamming_distance(array1, array2):
    return sum(el1 != el2 for el1, el2 in zip(array1, array2))



def random_hex_string(length=6):
    return "#" + "".join(random.choices(string.hexdigits, k=length))

def convert_reads_to_pileup(reads):
    barcode_freq_dict = Counter()    
    for read in reads:
        barcode_freq_dict[tuple(read)] += 1
    return dict(barcode_freq_dict)

def reduce_saturation(hex_color, saturation_factor=0.7):  # Claude wrote this
    """
    Reduce the saturation of a hex color.

    Parameters:
    - hex_color: A color in hex format (e.g., '#FF5733' or 'FF5733')
    - saturation_factor: Factor to multiply saturation by (0-1)

    Returns:
    - Hex color with reduced saturation
    """
    # Remove # if present
    hex_color = hex_color.lstrip("#")

    # Convert hex to RGB (0-1 scale)
    r = int(hex_color[0:2], 16) / 255.0
    g = int(hex_color[2:4], 16) / 255.0
    b = int(hex_color[4:6], 16) / 255.0

    # Convert RGB to HSV
    h, s, v = colorsys.rgb_to_hsv(r, g, b)

    # Reduce saturation
    s = s * saturation_factor

    # Convert back to RGB
    r, g, b = colorsys.hsv_to_rgb(h, s, v)

    # Convert back to hex
    hex_color = f"#{int(r*255):02x}{int(g*255):02x}{int(b*255):02x}"

    return hex_color

def random_professional_color(saturation_factor=0.7):
    random_hex = f"#{random.randint(0, 0xFFFFFF):06x}"
    return reduce_saturation(random_hex, saturation_factor)


# Generate a list of professional-looking colors
def generate_professional_colors(n, saturation_factor=0.7):
    return [random_professional_color(saturation_factor) for _ in range(n)]

def reorder_patterns_and_vectors(all_ids, all_vectors, ordering="mean"):
    if ordering == "mean":
        rank_by = [np.mean(vector) for vector in all_vectors]
    if ordering == "difference":
        rank_by = [vector[-1] - vector[0] for vector in all_vectors]
    if ordering == "end":
        rank_by = [vector[-1] for vector in all_vectors]
    if ordering == "start":
        rank_by = [vector[-1] for vector in all_vectors]
    all_vectors = [x for _, x in sorted(zip(rank_by, all_vectors), reverse=True)]
    all_ids = [x for _, x in sorted(zip(rank_by, all_ids), reverse=True)]
    new_reorder_by = []
    for i in range(0, len(all_ids)):
        new_reorder_by.append(i * (-1) ** i)
    all_vectors = [x for _, x in sorted(zip(new_reorder_by, all_vectors), reverse=True)]
    all_ids = [x for _, x in sorted(zip(new_reorder_by, all_ids), reverse=True)]
    return all_ids, all_vectors



def generate_colours(all_ids,all_vectors,sat_factor_1,sat_factor_2,is_subsweep=False):
    if not is_subsweep:
        random_colours = generate_professional_colors(len(all_ids), saturation_factor=1)
        for i, barcode in enumerate(all_ids):
            if max(all_vectors[i]) > 0.05:
                random_colours[i] = reduce_saturation(
                    random_colours[i], saturation_factor=sat_factor_1
                )
            else:
                random_colours[i] = reduce_saturation(
                    random_colours[i], saturation_factor=sat_factor_2
                )
        return random_colours
    else:
        random_colours = generate_professional_colors(len(all_ids), saturation_factor=1)
        for i, barcode in enumerate(all_ids):
            if max(all_vectors[i]) > 0.025:
                random_colours[i] = reduce_saturation(
                    random_colours[i], saturation_factor=sat_factor_1
                )
            else:
                random_colours[i] = reduce_saturation(
                    random_colours[i], saturation_factor=sat_factor_2
                )
            if all_vectors[i][-1]<all_vectors[i][0] and max(all_vectors[i])>0.01:
                new_color = "#00"+random_colours[i][3:]
                random_colours[i] = reduce_saturation(new_color,0.8)
            if all_vectors[i][-1]>all_vectors[i][0] and max(all_vectors[i])>0.01:
                new_color = "#FF"+random_colours[i][3:]
                random_colours[i] = reduce_saturation(new_color,0.8)
        return random_colours

def get_all_vectors_and_ids(pileups_list):
    all_ids = []
    for i in range(0,len(pileups_list)):
        all_ids = all_ids + list(pileups_list[i].keys())
    all_ids = list(set([tuple(y) for y in all_ids]))
    all_vectors = []
    for k, id in enumerate(all_ids):
        vector = []
        for j in range(0, len(pileups_list)):
            if id in pileups_list[j].keys():
                vector.append(pileups_list[j][id] / sum(list(pileups_list[j].values())))
            else:
                vector.append(0)
        all_vectors.append(vector)
    return all_ids,all_vectors


def get_reads_and_ages_lists(id, num_of_samples,start,metadata):
    dfs = []
    age_at_sample_collection_arr = []
    for i in range(1, num_of_samples+1):
        try:
            with open(f"/Users/samhackett/Methylation/haematopoeisis/ten_mer_pkl_files/{id}_s{i}_ten_mers.pkl", "rb+") as f:
                df = pkl.load(f)
                dfs.append(df)
            metadata_row = metadata[metadata["TEMP SAMPLE ID"]==f"{id}_s{i}"]
            age_at_sample_collection_arr.append(list(metadata_row["Age at SampleTaken (yrs)"])[0])
        except:
            print(f"{id}_s{i} not available")
            continue
    reads_list = []
    for df in dfs:
        row = df[df["Start"] == start]
        readsds_df = row["Reads"]
        if len(readsds_df) > 0:
            reads = list(row["Reads"])[0]
        else:
            reads = []
        reads_list.append(reads)
    return reads_list, age_at_sample_collection_arr

def longitudinal_barcode_plot(
    age_at_sample_collection_arr,pileups_list, ordering="mean", sat_factor_1=0.7, sat_factor_2=0.1, to_show=True,is_subsweep=False
):
    all_ids,all_vectors = get_all_vectors_and_ids(pileups_list)
    all_ids,all_vectors = reorder_patterns_and_vectors(all_ids,all_vectors,ordering)
    random_colours = generate_colours(all_ids,all_vectors,sat_factor_1,sat_factor_2,is_subsweep)
    draw_barcode_plot(age_at_sample_collection_arr,all_vectors, random_colours, to_show)

def reorder_reads_freq(reads,pileups_list,ordering="mean"):
    all_ids, all_vectors = get_all_vectors_and_ids(pileups_list)
    all_ids, all_vectors = reorder_patterns_and_vectors(all_ids, all_vectors,ordering)
    reordered_pileup = []
    for id in all_ids:
        count = len([x for x in reads if tuple(x) == id])
        if count>0:
            for i in range(count):
                reordered_pileup.append(list(id))
    return reordered_pileup



def make_longitudinal_barcode_plot(reads_list, age_at_sample_collection_arr,to_save=False, to_save_as = "",ordering="mean",is_subsweep=False):
    random.seed(126)
    pileups_list = []
    for reads in reads_list:
        #if len(reads)<100:
        #    print("!!! DEPTH TOO LOW !!!")
        #    return 0 
        pileups_list.append(convert_reads_to_pileup(reads))
    longitudinal_barcode_plot(age_at_sample_collection_arr,pileups_list, ordering=ordering, sat_factor_1=0.7, sat_factor_2=0.2, to_show=False,is_subsweep=is_subsweep)
    plt.xticks(age_at_sample_collection_arr)
    plt.xlim(min(age_at_sample_collection_arr),max(age_at_sample_collection_arr))
    plt.ylim(0,1)
    plt.yticks([])
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    if to_save:
        plt.savefig(to_save_as,format="svg",transparent="True",bbox_inches="tight")
    plt.show()


def make_longitudinal_barcode_plot_sim(pileups_list, age_at_sample_collection_arr,to_save=False, to_save_as = "",ordering="mean",is_subsweep=False):
    longitudinal_barcode_plot(age_at_sample_collection_arr,pileups_list, ordering=ordering, sat_factor_1=0.7, sat_factor_2=0.2, to_show=False,is_subsweep=is_subsweep)
    plt.xticks(age_at_sample_collection_arr)
    plt.xlim(min(age_at_sample_collection_arr),max(age_at_sample_collection_arr))
    plt.ylim(0, 1)
    plt.yticks([])
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    if to_save:
        plt.savefig(to_save_as,format="svg",transparent="True",bbox_inches="tight")
    plt.show()

def draw_barcode_plot(age_at_sample_collection_arr,list_of_lists, colours, to_show=True):
    """
     a muller plot 
    Takes a list of the read frequencies at each timepoint and a list of barcode colours.
    Makes a muller plot with these frequencies and colours. 
    """
    cm = 0.393701
    fig = plt.figure(figsize=(30*cm, 21*cm))
    total = np.zeros_like(list_of_lists[0])
    for i, list in enumerate(list_of_lists):
        last_total = total.copy()
        total += np.array(list)
        plt.fill_between(age_at_sample_collection_arr, last_total, total, color=colours[i],rasterized=False,edgecolor="None") #Incredibly annoying rendering problem tha I wan o fix
        if max(np.array(total) - np.array(last_total)) > 0.01 and i!=0:
            plt.plot(age_at_sample_collection_arr,last_total,color="black",linewidth=1,zorder=1000000)
            plt.plot(age_at_sample_collection_arr,total,color="black",linewidth=1,zorder=1000000)
    ax = plt.gca()
    #ax.set_xlim(min(age_at_sample_collection_arr), max(age_at_sample_collection_arr))
    #ax.set_ylim(0, 1)
    ax.set_xticks([])
    #plt.tight_layout(pad=0)
    if to_show:
        plt.show()




# Function which adds a line of the correct height and pattern for a purple green pileup
def add_line_for_purple_green_pileup_long(x_start,y_start,height,barcode, ax,horizontal_width=0.99):
    color_map = {'0':'#008344','1':"purple","nan":"grey"}
    k = len(barcode)
    for j, bit in enumerate(barcode):
        if bit:
            ax.add_patch(plt.Rectangle((x_start+j*horizontal_width, y_start), horizontal_width, height, color=color_map[str(bit)],edgecolor="purple",linewidth=0.1))
        else:
            ax.add_patch(plt.Rectangle((x_start+j*horizontal_width, y_start), horizontal_width, height, color=color_map[str(bit)],edgecolor="#008344",linewidth=0.1))
    #if j<k-1:
        #ax.add_patch(plt.Rectangle(((j+horizontal_width)*1/k, y_start+height/4), (1-horizontal_width)/ k, height/2, color="grey"))
            


def purple_green_pileup_for_long(read_patterns:list,x_start,width=0.3):
    if isinstance(read_patterns,dict):
        raise ValueError("purple_green_pileup takes a list of reads, not a dict as input (but annoyingly doesn't raise an error and plots something else instead.)")
    ax = plt.gca()
    y_pos = 0 
    count = 0
    kmer_length = len(read_patterns[0])
    for j in range(0,kmer_length):
        heights = [] 
        height = 0
        last_val = read_patterns[0][j]
        states = []
        for pattern in read_patterns:
            val = pattern[j]
            if val == last_val:
                height+=1/len(read_patterns)
            else:
                heights.append(height)
                states.append(last_val)
                height = 1/len(read_patterns)
            last_val = val
        heights.append(height)
        states.append(val)
        height = 0 
        y_pos = 0
        color_map = {'0':'#008344','1':"purple","nan":"grey","h1":"red","h2":"blue"}

        for i in range(0,len(heights)):
            ax.fill_between([x_start+width*(j)/kmer_length,x_start+width*(j+1)/(kmer_length)-width/(kmer_length*10)],[y_pos,y_pos],[y_pos + heights[i],y_pos + heights[i]],color=color_map[str(states[i])],edgecolor="none")
            y_pos += heights[i]
"""
    y_pos=0
    for i, binary_string in enumerate(read_patterns):
        count+=1
        if i>0 and binary_string!=read_patterns[i-1]:
            if count/len(read_patterns)>0.02:
                ax.plot([x_start,x_start+width],[y_pos,y_pos],color="white",zorder=1000,linewidth=0.5)
                #ax.plot([x_start,x_start+1],[y_pos-count*height/len(read_patterns),y_pos-count*height/len(read_patterns)],color="white",zorder=1000,linewidth=0.5)
                count = 0
        y_pos+=1/len(read_patterns)
    for i in range(0,kmer_length):
        ax.plot([x_start+i*width/kmer_length,x_start+i*width/kmer_length],[0,1],color="white",zorder=100,linewidth=0.5)
"""



def get_reads_and_ages_lists_hap(id,hap, num_of_samples,epiallele_index,int_good_epis,metadata):
    dfs = []
    age_at_sample_collection_arr = []
    for i in range(1, num_of_samples+1):
        try:
            with open(f"/Users/samhackett/Methylation/haematopoeisis/ten_mer_pkl_files/{id}_s{i}_ten_mers_{hap}.pkl", "rb+") as f:
                df = pkl.load(f)
                dfs.append(df)
            metadata_row = metadata[metadata["TEMP SAMPLE ID"]==f"{id}_s{i}"]
            age_at_sample_collection_arr.append(list(metadata_row["Age at SampleTaken (yrs)"])[0])
        except:
            print(f"{id}_s{i} not available")
            continue
    start = int_good_epis[epiallele_index]
    reads_list = []
    for df in dfs:
        row = df[df["Start"] == start]
        readsds_df = row["Reads"]
        if len(readsds_df) > 0:
            reads = list(row["Reads"])[0]
        else:
            reads = []
        reads_list.append(reads)
    return reads_list, age_at_sample_collection_arr

def get_reads_and_ages_lists_new_hap(id,hap, num_of_samples,start,int_good_epis,metadata):
    dfs = []
    age_at_sample_collection_arr = []
    for i in range(1, num_of_samples+1):
        try:
            with open(f"/Users/samhackett/Methylation/haematopoeisis/final_ten_mer_pkl_files/final_{id}_s{i}_ten_mers_{hap}.pkl", "rb+") as f:
                df = pkl.load(f)
                dfs.append(df)
            metadata_row = metadata[metadata["TEMP SAMPLE ID"]==f"{id}_s{i}"]
            age_at_sample_collection_arr.append(list(metadata_row["Age at SampleTaken (yrs)"])[0])
        except:
            print(f"{id}_s{i} not available")
            continue
    reads_list = []
    for df in dfs:
        row = df[df["Start"] == start]
        readsds_df = row["Reads"]
        if len(readsds_df) > 0:
            reads = list(row["Reads"])[0]
        else:
            reads = []
        reads_list.append(reads)
    return reads_list, age_at_sample_collection_arr

def freq_at_start_function(vector):
    if vector[0]!=0.0:
        return vector[0]
    else:
        return np.mean(vector)/100 #there's a really annoying artefact where sites are not well ordered if they aren't present at all at the end, so we just break ties by looking at the mean frequency, which can never be zero

def freq_at_end_function(vector):
    if vector[-1]!=0.0:
        return vector[-1]
    else:
        return np.mean(vector)/100 #there's a really annoying artefact where sites are not well ordered if they aren't present at all at the end, so we just break ties by looking at the mean frequency, which can never be zero

def reorder_patterns_and_vectors_new_layout(cent1,cent2,all_ids, all_vectors, ordering="difference"):
    all_ids_1 = [x for x in all_ids if hamming(x,cent1)<=hamming(x,cent2)]
    all_ids_2 = [x for x in all_ids if hamming(x,cent2)<hamming(x,cent1)]
    all_vectors_1 = []
    all_vectors_2 = []
    for id,vector in zip(all_ids,all_vectors):
        if id in all_ids_1:
            all_vectors_1.append(vector)
        elif id in all_ids_2:
            all_vectors_2.append(vector)
    #print(f"Cent1 is {cent1}")
    #print(f"All_ids_1 is {all_ids_1}")
    #print(f"All_ids_1 is {all_ids_2}")
    #print(f"Cent1 is {cent2}")
    if ordering == "mean":
        rank_by_1 = [np.mean(vector) for vector in all_vectors_1]
        rank_by_2 = [np.mean(vector) for vector in all_vectors_2]
    if ordering == "difference":
        rank_by_1 = [vector[-1] - vector[0] for vector in all_vectors_1]
        rank_by_2 = [vector[-1] - vector[0] for vector in all_vectors_2]
    if ordering == "end":
        rank_by_1 = [freq_at_end_function(vector) for vector in all_vectors_1]
        rank_by_2 = [freq_at_end_function(vector) for vector in all_vectors_2]
    if ordering == "start":
        rank_by_1 = [vector[-1] for vector in all_vectors_1]
        rank_by_2 = [vector[-1] for vector in all_vectors_2]
    if ordering == "max":
        rank_by_1 = [max(vector) for vector in all_vectors_1]
        rank_by_2 = [max(vector) for vector in all_vectors_2]
    if ordering == "jump":
        rank_by_1 = [vector[-1]-vector[-2] for vector in all_vectors_1]
        rank_by_2 = [vector[-1]-vector[-2] for vector in all_vectors_2]
    all_vectors_ids_dict_1 = dict(zip(all_ids_1,all_vectors_1))
    all_ids_1_sorted = [x for _, x in sorted(zip(rank_by_1, all_ids_1),reverse=True)]
    all_vectors_1_sorted = []
    for id in all_ids_1_sorted: #You need to do this in a slightly annoying way to make sure that all_vectors and all_ids are sorted in the same way if rank_by has duplicate values.
        all_vectors_1_sorted.append(all_vectors_ids_dict_1[id])
    all_vectors_ids_dict_2 = dict(zip(all_ids_2,all_vectors_2))
    all_ids_2_sorted = [x for _, x in sorted(zip(rank_by_2, all_ids_2))]
    all_vectors_2_sorted = []
    for id in all_ids_2_sorted:
        all_vectors_2_sorted.append(all_vectors_ids_dict_2[id])
    all_vectors_1 = all_vectors_1_sorted
    all_vectors_2 = all_vectors_2_sorted
    all_ids_1 = all_ids_1_sorted
    all_ids_2 = all_ids_2_sorted
    all_vectors = all_vectors_2+all_vectors_1
    all_ids = all_ids_2+all_ids_1
    return all_ids, all_vectors 



def make_longitudinal_barcode_plot_with_pileups_new_layout(reads_list, age_at_sample_collection_arr,to_save=False, to_save_as = "",ordering="difference",is_subsweep=False,width=0.3,use_final_timepoint_for_cent = False):
    pileups_list = []
    for reads in reads_list:
        if len(reads)<100:
            print("!!! DEPTH TOO LOW !!!")
        pileups_list.append(convert_reads_to_pileup(reads))
    age_at_sample_collection_arr = (np.array(age_at_sample_collection_arr)-min(age_at_sample_collection_arr))/(max(age_at_sample_collection_arr)-min(age_at_sample_collection_arr))
    all_ids,all_vectors = longitudinal_barcode_plot_new_layout(reads_list,age_at_sample_collection_arr,pileups_list, ordering=ordering, sat_factor_1=0.7, sat_factor_2=0.2, to_show=False,is_subsweep=is_subsweep,use_final_timepoint_for_cent=use_final_timepoint_for_cent)
    ax = plt.gca()
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['bottom'].set_visible(False)
    ax.spines['left'].set_visible(False)
    start_reads = reads_list[0]
    reordered_start_reads = reorder_reads_new_layout(start_reads,all_ids)
    end_reads = reads_list[-1]
    reordered_end_reads = reorder_reads_new_layout(end_reads,all_ids)
    x_start = min(age_at_sample_collection_arr)-1*width
    purple_green_pileup_for_long(reordered_start_reads,x_start,width=width)
    purple_green_pileup_for_long(reordered_end_reads,max(age_at_sample_collection_arr),width=width)
    ax.set_yticks([])
    if to_save:
        plt.savefig(to_save_as,format="svg",transparent="True",bbox_inches="tight")
    plt.show()


def longitudinal_barcode_plot_new_layout(
    reads_list,age_at_sample_collection_arr,pileups_list, ordering="mean", sat_factor_1=0.7, sat_factor_2=0.1, to_show=True,is_subsweep=False,use_final_timepoint_for_cent = False,
): 
    if use_final_timepoint_for_cent:
        reads_for_cent = reads_list[-1]
    else:
        reads_for_cent = reads_list[0]
    _,cent1,cent2 = find_two_centroids_and_vaf(reads_for_cent,1)
    #print(f"Cents with ham distance 1  are {cent1},{cent2}")
    _,largest_barcode_1,largest_barcode_2 = find_two_centroids_and_vaf(reads_for_cent,0)
    #print(f"Largest two barcodes are {largest_barcode_1},{largest_barcode_2}")
    all_ids,all_vectors = get_all_vectors_and_ids(pileups_list)
    all_ids,all_vectors = reorder_patterns_and_vectors_new_layout(cent1,cent2,all_ids,all_vectors,ordering)
    random_colours = generate_colours(all_ids,all_vectors,sat_factor_1,sat_factor_2,is_subsweep)
    draw_barcode_plot(age_at_sample_collection_arr,all_vectors, random_colours, to_show)
    return all_ids,all_vectors


def reorder_reads_new_layout(reads,all_ids_in_order):
    reordered_reads = []
    for id in all_ids_in_order:
        count = len([x for x in reads if tuple(x) == tuple(id)])
        if count>0:
            for i in range(count):
                reordered_reads.append(list(id))
    return reordered_reads

