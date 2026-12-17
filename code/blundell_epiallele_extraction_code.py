import sys
import pysam
import re
import time
import pandas as pd
import itertools
import glob
import json
import ujson
import itertools
import pickle as pkl 
import numpy as np

def lines_to_list(file):
    """
    Input: A file with each element on a different line.
    Function: To turn the file into a list
    Output: A list
    """
    with open(file, "r") as f:
        lines = f.readlines()
        lines = [line.strip() for line in lines]
    return lines

def open_dic(filepath):
    """
    Input: File path to dictionary
    Function: Open a dictionary that was saved using ujson
    Output: Loaded dictionary
    """
    with open(filepath,"r") as file:  
        print("loading "+filepath)
        dict = json.load(file)
        print("Loaded "+ filepath)
    return dict

def epiallele_patterns(k_mer):
    """
    Input: Integer of the K-mer. Number of CpG sites in a epiallele
    Function: Get the possible epiallele patterns, in string format and sorted.
    Output: List of the epiallele patterns 
    """
    epiallele_patt = []
    pattern = [0] * k_mer
    pat = [str(i) for i in pattern]
    locus_state = ''.join(pat)
    epiallele_patt.append(locus_state)
    for i in range(k_mer):
        pattern[i] = 1
        perm = itertools.permutations(pattern)
        perm = sorted(set(perm))
        for pat in perm:
            pat = [str(i) for i in pat]
            locus_state = ''.join(pat)
            epiallele_patt.append(locus_state)
    return epiallele_patt

def output_dict(dictionary, outputfile):
    """
    Input: Dictionary, output pathway
    Function:Output the final dictionary of the epialle dictionaries
    """
    with open(str(outputfile), 'w') as f:
        ujson.dump(dictionary, f)
    return


def region_count(count):
    """
    Input: Numeric count
    Function: To print the every 1000 in count. Helps tracks progress (~5500 target regions)
    Output: Updated count (+1)
    """
    count += 1
    if count % 1000 == 0:
        print(count)
    return count

def get_BAM(bam_path,sampleIDs,sample):
    """
    Input: Pathway to folder with all BAM files, a file with sampleIDs, the sample of intererst
    Function: To find the correct BAM file that matches with the sample #Quicker way is to find the right SLX and UDI and then just search if it is in the bam file.
    Output: The matched BAM file or exits the programme.
    """
    bam_files = glob.glob(bam_path+ "/sorted*.bam")
    samples_df = pd.read_csv(sampleIDs,sep=",", usecols=["SLX","UDI","Sample ID"])
    condition = samples_df["Sample ID"] == sample
    sample_info = samples_df[condition]
    sample_SLX = str(sample_info["SLX"].values[0])
    sample_UDI = str(sample_info["UDI"].values[0])
    for BAM in bam_files:  
        if sample_SLX in BAM and sample_UDI in BAM:
            # print("matched sample with a bam file")
            # print(BAM, sample)
            # print(sample_SLX, sample_UDI)
            return BAM
    print("NO MATCH")
    print(sample)
    sys.exit("Exiting programme. The sample "+ sample+" has no match to a BAM file")

def kmer_comb(k_mer):
    """
    Input: The number of CpG's in an epiallele
    Function: To create a dictionary holding the epiallele patterns as keys and the index count as values. 
    Output: Dictionary of epiallele patterns
    """
    #{(0, 0, 0, 0, 0, 0, 0, 0): 0, (0, 0, 0, 0, 0, 0, 0, 1): 1} patter:index
    pattern = [0] * k_mer
    c = 0 
    comb_dict = {}
    comb_dict["0"*k_mer] = c #Append all 0's
    for i in range(k_mer):
        pattern[i] = 1
        perm = itertools.permutations(pattern)
        perm = sorted(set(perm))
        for pat in perm:
            c += 1
            pat = [str(i) for i in pat]
            locus_state = ''.join(pat)
            comb_dict[locus_state] = c
    return comb_dict

def get_CPG(read,seq_type):
    """
    Input: A Read from pysam, whether this is "paired" end of "single"
    Function: Get the position for the CpG sites, the methylated and unmethylated.
    Output: Three lists containing positions for all CpG sites in the read, methylated CpG, and unmethylated CpG sites.
    """        
    xm_tag=read.get_tag('XM')
    Zs = re.finditer('Z', xm_tag)
    Z_index=[Z.start() for Z in Zs]
    zs = re.finditer('z', xm_tag)
    z_index=[z.start() for z in zs]

    #BAM is 0 based and bed files are 1 based. Could +1 to everything then -1 to reverse. 
    #OR just +1 to the forward. 
    if seq_type == "single":
        if read.is_reverse is True:
            read_start=read.reference_start
        if read.is_reverse is False: #(Foward strand)
            read_start=read.reference_start+1

    elif seq_type == "paired":
        flag = read.flag   #Flag 83/163=negative strand, flag 99/147=positive 
        read_start=read.reference_start +1 #Have to +1 because there is a 0 base and 1 base disparency. 

        if (flag == 163) or (flag == 83):
            read_start-= 1
    else: 
        print("Please input either 'single' or 'paired' for whether the sequencing data is paired or single.")
        sys.exit("Exiting the program...")

    Z_coor= [x+read_start for x in Z_index]
    z_coor= [x+read_start for x in z_index]
    CpG_coor = Z_coor + z_coor
    CpG_coor.sort()

    return (CpG_coor, Z_coor, z_coor)

def get_epialleles(CpG_number,k_mer,CpG_coor,Z_coor,z_coor):
    """
    Input: The list of all CpG positions in the read, k_mer size,  
    Function: From the read, extract all possible epialleles.
    Output: Return a list of string epialleles ('0000')
    """  
    epialleles={}
    elocus_number = CpG_number - (k_mer-1)
    methyl_list = []
    for pos in CpG_coor:
        if pos in Z_coor: methyl_list.append(1)
        if pos in z_coor: methyl_list.append(0)
    for k in range(0, elocus_number):
        epialleles[k] = ''.join(str(e) for e in methyl_list[k:(k+k_mer)])
    return epialleles,elocus_number

def record_CpG(CpG_number,readCpG_dict):
    """
    Input: The number of CpG in a read, Dictionary holding the statisics
    Function: To record the number of CpG sites per read
    Output: The edited dictionary.
    """    
    if CpG_number in readCpG_dict.keys():
        readCpG_dict[CpG_number]+=1
    else:
        readCpG_dict[CpG_number]=1
    return

def record_read_length(length,readlength_dict):
    """
    Input: The  length of a read, Dictionary holding the statisics
    Function: To record the length of the read.
    Output: The edited dictionary.
    """
    if length in readlength_dict.keys():
        readlength_dict[length]+=1
    else:
        readlength_dict[length]=1
    return

def add_patt_dic(pattern,pat_dict,readnumber_dict,elocus,comb_dict,epiallele_names,qname):
    """
    Input: The string epiallele, dic holding the epialleles fq, the dic holding statistics, the elocus, the dic holding patters & index, the dic holding names of reads, the read name. 
    Function: To record this epiallele in all relevant dictinaries. Especially to pattern dictionary
    Output: Updates dictionaries (pat_dict, readnumber_dict,epiallele_names)
    """    
    index = comb_dict[pattern]
    epi_fq_list = pat_dict[elocus]["epi_patt_fq"]
    epi_fq_list[index] += 1
    pat_dict[elocus]["elocus_cov"]+=1
    readnumber_dict["Total_epialleles_mapped"]+=1
    pat_dict[elocus]["epi_patt_fq"] = epi_fq_list
    epiallele_names[elocus]["coverage"] += 1 
    epiallele_names[elocus]["names"][index].append(qname)
    return pat_dict, readnumber_dict,epiallele_names

def initiate_elocus(elocus, pat_dict,CpG_coor,elocus_index,k_mer,epiallele_names):
    """
    Input: elocus, Dicholding the epialleles, list of CpG positions and index of the starting epiallele, number of CpG in an epiallele, dic holding read names.
    Function: For new epiallele location (elocus). Add as a key and initiate the dictionary of values for counting the epiallele pat in pat_dict and recording the epiallele names in epiallele_names
    Output: Dictionary holding the epialleles and read names.
    """    
    pat_dict[elocus] = {"elocus_coor":CpG_coor[elocus_index:(elocus_index+k_mer)],"elocus_cov":0,"epi_patt_fq":[0]*(2**k_mer)}
    epiallele_names[elocus] = {"coverage":0,"names":{}}
    for i in range((2**k_mer)):
        epiallele_names[elocus]["names"][i] = []
    return pat_dict,epiallele_names

def filter_paired_overlap(epiallele_names,pat_dict,epiallele_removed_overlap):
    """
    Input: dictionary with read name of extracted epiallele, dictionary holding the epialleles frequency, epialleles removed count. 
    Function: At the end of extracting all epialleles for a searched region, adjust the epiallele pattern frequency at each elocus in pat_dict, so that any epialleles from the same read (r1 or r2) are removed and not counted twice.
    Output: The adjusted epiallele pattern frequency, and the updated epiallele removed overlap. 
    """
    for elocus in epiallele_names:
        remove_cov = 0
        for index in epiallele_names[elocus]["names"]:
            readnames = epiallele_names[elocus]["names"][index]
            n_readnames = len(readnames) 
            unique_epialleles = set(readnames)
            n_unique = len(unique_epialleles)
            if n_readnames != n_unique:
                pat_dict[elocus]["epi_patt_fq"][index] = n_unique
                remove_cov += (n_readnames - n_unique)
        pat_dict[elocus]["elocus_cov"] -= remove_cov
        epiallele_removed_overlap  += remove_cov
    return pat_dict,epiallele_removed_overlap

def remove_eloci_spacing(pat_dict,max_spacing,readnumber_dict):
    """
    Input: Dictionary holding the epialleles, dictionary holding statistics
    Function: Removes eloci with internal spacing between any 2 CpGs > max_spacing
    Output: Dictionary holding the epialleles, dictionary holding statistics
    """    
    eloci_excluded_by_spacing = 0
    for t in list(pat_dict.keys()):
        CpG_coor=pat_dict[t]["elocus_coor"]
        differences = [t - s for s, t in zip(CpG_coor, CpG_coor[1:])]
        for d in differences:
            if d > max_spacing:
                pat_dict.pop(t, None)
                eloci_excluded_by_spacing+=1
        readnumber_dict["eloci_excluded_by_spacing"] = eloci_excluded_by_spacing
    return pat_dict,readnumber_dict

def record_eloci_cov(cov,cov_dic):
    """
    Input: a list of all the eloci coverages, cov_dic a dictionary to record the frequency of each coverage
    Function: To record the frequency of each eloci coverage.
    Output: A updated cov_dic which will be recorded in teh readnumber dict
    """
    unique_cov = set(cov)
    cov_dic = dict.fromkeys(unique_cov, 0)
    for i in cov:
        cov_dic[i] += 1
    return cov_dic

def remove_low_cov(pat_dict,readnumber_dict,min_cov):
    """
    Input: pat_dict - has epiallele details, readnumber_dict - to record details, min_cov
    Function: Removes eloci with insufficient read coverage, as defined by min_cov. After filtering record the total number of eloci, the number eloci removed, and the coverage
    Output: A filtered dictionary and updated read number dictionary.
    """    
    eloci_excluded_by_cov = 0
    cov = []
    for r in list(pat_dict.keys()): #list is used because we are deleting keys so will error without
        elocus_coverage=pat_dict[r]["elocus_cov"]
        if elocus_coverage < min_cov:
            del pat_dict[r]
            eloci_excluded_by_cov+=1
        else:
            cov.append(elocus_coverage)
            
    readnumber_dict["eloci_excluded_by_cov"]=eloci_excluded_by_cov
    readnumber_dict["Total_eloci_number"]=len(pat_dict)
    readnumber_dict["coverage_of_eloci"] = record_eloci_cov(cov,readnumber_dict["coverage_of_eloci"])
    return readnumber_dict, pat_dict
    
def main(BAM,sample,seq_type):
    """
    Input: 
    BAM - Filename for the bam of interest
    sample - Sample of interest "C90_002_s1"
    bam_path - Pathway of folder with all BAMs
    seq_type - Whether the data comes from paired end or single.
    """    
    start_time = time.time()

    min_cov = 1
    max_spacing = 1000000
    k_mer = 10
    samfile = pysam.AlignmentFile(BAM, "rb")
    pat_dict={}
    readnumber_dict={"Total_epialleles_mapped":0 ,"number_of_CpG_in_reads":{},"length_of_read":{},"coverage_of_eloci":{},"bam_totalmapped_reads":samfile.mapped}
    comb_dic = kmer_comb(k_mer) 
    reads_excluded_less_kmer = reads_excluded_by_cigar = read_excluded_duplicate = epiallele_removed_overlap = count= 0
    epiallele_names = {}
    count = region_count(count)
    iter = samfile.fetch()
    for read in iter:
        if read.is_duplicate:
            read_excluded_duplicate += 1
        elif len(read.cigarstring)>4:
            #Only want exact matches. As reads are < 1000 (average 140bp), no cigar string should be greater than 4. 140M means 140 bp exact matched.   
            reads_excluded_by_cigar+=1
        else:
            qname = read.qname
            chromosome = read.reference_name
            CpG_coor, Z_coor, z_coor = get_CPG(read,seq_type)
            CpG_number = len(CpG_coor)
            record_CpG(CpG_number,readnumber_dict["number_of_CpG_in_reads"])
            record_read_length(read.query_length,readnumber_dict["length_of_read"])
            if CpG_number >= k_mer: 
                epialleles,elocus_number = get_epialleles(CpG_number,k_mer,CpG_coor,Z_coor,z_coor)
                for elocus_index in range(elocus_number):
                    elocus = chromosome + "_" + str(CpG_coor[elocus_index])
                    if elocus in pat_dict.keys(): #Need a seperate check for if it is in the epiallele_name IF going to empty it for every region!!!
                        pat_dict,readnumber_dict,epiallele_names = add_patt_dic(epialleles[elocus_index],pat_dict,readnumber_dict,elocus,comb_dic,epiallele_names,qname)
                    else:
                        pat_dict,epiallele_names = initiate_elocus(elocus, pat_dict,CpG_coor,elocus_index,k_mer,epiallele_names)
                        pat_dict,readnumber_dict,epiallele_names = add_patt_dic(epialleles[elocus_index],pat_dict,readnumber_dict,elocus,comb_dic,epiallele_names,qname)
            else:
                reads_excluded_less_kmer += 1

    pat_dict,epiallele_removed_overlap = filter_paired_overlap(epiallele_names,pat_dict,epiallele_removed_overlap)
    pat_dict,readnumber_dict = remove_eloci_spacing(pat_dict,max_spacing,readnumber_dict)
    readnumber_dict,pat_dict = remove_low_cov(pat_dict,readnumber_dict,min_cov)
    readnumber_dict["reads_exlcuded_by_cigar"] = reads_excluded_by_cigar
    readnumber_dict["read_excluded_duplicate"] = read_excluded_duplicate
    readnumber_dict["epiallele_removed_paired_overlap"] = epiallele_removed_overlap 
    readnumber_dict["reads_excluded_less_kmer"] = reads_excluded_less_kmer
    epi_dict_file = "/Volumes/Sam_drive/ten_mer_files/"+sample +  "_epialleles_n" + str(k_mer) + "_cov" + str(min_cov)
    print(f"Outputting to {epi_dict_file}")
    output_dict(pat_dict, epi_dict_file)
    df = import_nicely(epi_dict_file,k_mer)
    print("saving to",f"/Volumes/Sam_drive/ten_mer_files/blundell_epialleles_df_{sample}_cov{min_cov}.pkl")
    with open(f"/Volumes/Sam_drive/ten_mer_files/blundell_epialleles_df_{sample}_cov{min_cov}.pkl","wb+") as f:
        pkl.dump(df,f)
    end_time = time.time()
    print("run time ",(end_time-start_time))
    return



def get_int_loc(string):
    return int(string.split("_")[1])

def get_entropy(arr):
    arr = [x for x in arr if x!=0]
    norm_arr = np.array(arr)/np.sum(arr)
    return -np.inner(norm_arr,np.log(norm_arr))

def convert_pattern_frequency_to_reads(pattern_frequency_arr,patterns):
    reads = []
    for i,count in enumerate(pattern_frequency_arr):
        for j in range(count):
            reads.append([int(x) for x in patterns[i]])
    return reads

def import_nicely(filename:str,kmer_length:int)->dict:
    epiallele_dict = pd.read_json(filename,dtype={"location":str},convert_dates=False)
    epiallele_dict = epiallele_dict.transpose()
    epiallele_dict = epiallele_dict.rename(columns={"elocus_coor":"elocus_coordinates","elocus_cov":"elocus_coverage","epi_patt_fq":"pattern_frequency"})
    coordinates = []
    entropy_arr = []
    reads_arr = []
    j = 0 
    for _,row in epiallele_dict.iterrows():
        j+=1
        if j%1000==0:
            print(j/len(epiallele_dict))
        coordinates.append(row["elocus_coordinates"][0])
        entropy = get_entropy(row["pattern_frequency"])
        entropy_arr.append(entropy)
        patterns = epiallele_patterns(kmer_length)
        reads = convert_pattern_frequency_to_reads(row["pattern_frequency"],patterns)
        reads_arr.append(reads)
    epiallele_dict["start"] = coordinates
    epiallele_dict["entropy"] = entropy_arr
    epiallele_dict["reads"] = reads_arr
    return epiallele_dict




if __name__ == "__main__":
    # Arguments are 
    # BAM = "C92_033_s6.bam" - the name of the bam file you want to get epialleles from
    # sample = "C92_033_s6"  - the sample name (used to construct the output filenames)
    # seq_type= "paired"  - the kind of sequencing - single (for single end) or paired (for paired end)
    # So example command is 
    # python3 blundell_epiallele_extraction_code.py C92_033_s6.bam C92_033_s6 paired 
    BAM = sys.argv[1]
    sample = sys.argv[2]
    seq_type = sys.argv[3]
    main(BAM,sample,seq_type)