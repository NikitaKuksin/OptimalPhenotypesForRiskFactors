

from scipy.stats import chi2_contingency
from statistics import median
from copy import deepcopy, copy
from random import sample, seed
import pandas as pd
from statsmodels.stats.contingency_tables import Table2x2

from sklearn.metrics import confusion_matrix, accuracy_score, roc_auc_score, precision_score, f1_score, brier_score_loss
from math import fabs, log, ceil

from numpy import transpose, unique, argmax, argmin, append, gradient, where, diff, sign, delete, mean

import warnings
warnings.simplefilter("ignore")


class RiskFactor:

    name = ""
    predictor = ""
    min_threshold = None
    max_threshold = None

    def __init__(self, predictor = "X" ):
      self.name = ""
      self.predictor = predictor
      self.min_threshold = None
      self.max_threshold = None

    def setMinThreshold( self, min_threshold ):
      if self.min_threshold == None or self.min_threshold <= min_threshold:
        self.min_threshold = min_threshold
      elif self.min_threshold != None and self.min_threshold > min_threshold:
        pass
      else:
        raise ValueError("RiskFactor: self.min_threshold > min_threshold")
      self.generationName()

    def setMaxThreshold( self, max_threshold ):
      if self.max_threshold == None or self.max_threshold >= max_threshold:
        self.max_threshold = max_threshold
      elif self.max_threshold != None and self.max_threshold < max_threshold:
        pass
      else:
        raise ValueError("RiskFactor: self.max_threshold < max_threshold")
      self.generationName()

    def generationName(self):
      min_name = ""
      if self.min_threshold != None:
        min_name = "(" + self.predictor + "≥" +  "{0:.2f}".format( float(self.min_threshold) ) + ")"
      max_name = ""
      if self.max_threshold != None:
        max_name = "(" + self.predictor + "<" +  "{0:.2f}".format( float(self.max_threshold) ) + ")"
      if min_name != "" and max_name != "":
        name = "(" + min_name + " И " + max_name + ")"
      elif min_name != "":
        name = min_name
      elif max_name != "":
        name = max_name
      else:
        name = ""
      self.name = name

    def modify( self, cutoff_threshold ):
      if cutoff_threshold.sign == "≥":
        self.setMinThreshold( min_threshold=cutoff_threshold.value )
      elif cutoff_threshold.sign == "<":
        self.setMaxThreshold( max_threshold=cutoff_threshold.value )
      self.generationName()


    def cutDataset( self, dataset ):
      if self.min_threshold != None:
        dataset = dataset.loc[ dataset[self.predictor] >= self.min_threshold ]
      if self.max_threshold != None:
        dataset = dataset.loc[ dataset[self.predictor] < self.max_threshold ]
      return dataset

    def assignZeroInvalidValues( self, dataset, column ):
      if self.min_threshold != None and self.max_threshold != None:
        dataset.loc[ ((dataset[self.predictor] < self.min_threshold) | (dataset[self.predictor] >= self.max_threshold)), (column) ] = 0
      elif self.min_threshold != None:
        dataset.loc[ (dataset[self.predictor] < self.min_threshold), (column) ] = 0
      elif self.max_threshold != None:
        dataset.loc[ (dataset[self.predictor] >= self.max_threshold), (column) ] = 0

    def separateFromRiskFactor( self, risk_factor ):
      if self.isOpenFromLeft() and risk_factor.isOpenFromLeft():
        self.min_threshold = risk_factor.max_threshold
      elif self.isOpenFromRight() and risk_factor.isOpenFromRight():
        self.max_threshold = risk_factor.min_threshold
      else:
        raise "Can`t seporate risk factor " + self.name + " - " + risk_factor.name
      self.generationName()

    def extractIntersection( self, risk_factor ):
      intersection_risk_factor = RiskFactor( self.predictor )
      if  risk_factor.min_threshold != None and self.isValueInside( risk_factor.min_threshold ):
        intersection_risk_factor.setMinThreshold( risk_factor.min_threshold )
      elif self.min_threshold != None and risk_factor.isValueInside( self.min_threshold ):
        intersection_risk_factor.setMinThreshold( self.min_threshold )

      if  risk_factor.max_threshold != None and self.isValueInside( risk_factor.max_threshold ):
        intersection_risk_factor.setMaxThreshold( risk_factor.max_threshold )
      elif self.max_threshold != None and risk_factor.isValueInside( self.max_threshold ):
        intersection_risk_factor.setMaxThreshold( self.max_threshold )

      intersection_risk_factor.generationName()
      return intersection_risk_factor

    def isValueInside( self, value ):
      min = True
      if self.min_threshold != None:
        min = value >= self.min_threshold
      max = True
      if self.max_threshold != None:
        min = value <= self.max_threshold
      return min and max

    def isOpen( self ):
      return self.isOpenFromLeft() or self.isOpenFromRight()

    def isOpenFromLeft( self ):
      return self.min_threshold == None

    def isOpenFromRight( self ):
      return self.max_threshold == None

    def isRiskFaktorInside( self, risk_factor ):
      if self.predictor != risk_factor.predictor:
        return False

      if self.isOpenFromLeft() and risk_factor.isOpenFromLeft():
        return self.max_threshold >= risk_factor.max_threshold
      elif self.isOpenFromRight() and risk_factor.isOpenFromRight():
        return self.min_threshold <= risk_factor.min_threshold
      elif not self.isOpen() and not risk_factor.isOpen():
        return self.min_threshold <= risk_factor.min_threshold and self.max_threshold >= risk_factor.max_threshold
      elif self.isOpenFromLeft() and not risk_factor.isOpen():
        return self.max_threshold >= risk_factor.max_threshold
      elif self.isOpenFromRight() and not risk_factor.isOpen():
        return self.min_threshold <= risk_factor.min_threshold
      else:
        return False

    def isRiskFaktorEqual( self, risk_factor ):
      return self.predictor == risk_factor.predictor and self.min_threshold == risk_factor.min_threshold and self.max_threshold == risk_factor.max_threshold

    def isRiskFaktorIntersection( self, risk_factor ):

      if self.predictor != risk_factor.predictor:
        return False

      if    self.min_threshold == None and risk_factor.min_threshold == None and self.max_threshold != None and risk_factor.max_threshold != None :
        max_point = risk_factor.max_threshold < self.max_threshold
        return max_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold == None and risk_factor.min_threshold != None and self.max_threshold != None and risk_factor.max_threshold == None :
        min_point = risk_factor.min_threshold < self.max_threshold
        return min_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold == None and risk_factor.min_threshold != None and self.max_threshold != None and risk_factor.max_threshold != None :
        min_point = risk_factor.min_threshold < self.max_threshold
        max_point = risk_factor.max_threshold < self.max_threshold
        return min_point or max_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold != None and risk_factor.min_threshold == None and self.max_threshold == None and risk_factor.max_threshold != None :
        max_point = self.min_threshold < risk_factor.max_threshold
        return max_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold != None and risk_factor.min_threshold == None and self.max_threshold != None and risk_factor.max_threshold != None :
        max_point = self.min_threshold < risk_factor.max_threshold and risk_factor.max_threshold < self.max_threshold
        return max_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold != None and risk_factor.min_threshold != None and self.max_threshold == None and risk_factor.max_threshold == None :
        return self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold != None and risk_factor.min_threshold != None and self.max_threshold == None and risk_factor.max_threshold != None :
        min_point = self.min_threshold < risk_factor.min_threshold
        max_point = self.min_threshold < risk_factor.max_threshold
        return min_point or max_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )
      elif  self.min_threshold != None and risk_factor.min_threshold != None and self.max_threshold != None and risk_factor.max_threshold == None :
        min_point = self.min_threshold < risk_factor.min_threshold and risk_factor.min_threshold < self.max_threshold
        return min_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )

      elif  self.min_threshold != None and risk_factor.min_threshold != None and self.max_threshold != None and risk_factor.max_threshold != None :
        min_point = self.min_threshold < risk_factor.min_threshold and risk_factor.min_threshold < self.max_threshold
        max_point = self.min_threshold < risk_factor.max_threshold and risk_factor.max_threshold < self.max_threshold
        return min_point or max_point or self.isRiskFaktorInside( risk_factor ) or risk_factor.isRiskFaktorInside( self )

class CutoffThreshold:

    value = None
    predictor = ""
    weigh = None
    sign = ""
    p_value = None
    min_samples = None
    add_rule = None

    def __init__(self, value, predictor, min_samples = 50 ):
      self.value = value
      self.predictor = predictor
      self.predictor = predictor
      self.min_samples = min_samples
      self.weigh = None
      self.auc = None
      self.add_rule = "__addRule__"
      self.threshold = "__Threshold__"

    def getProbability( self, y_data ):
      return sum( y_data )/len( y_data )

    def getSupport( self, y_data, y_data_full ):
      return sum( y_data )/sum( y_data_full )

    def getA( self, y_data_correct ):
      return sum( y_data_correct )

    def calculateAUC( self, dataset, y_data, y_base_prob, y_prob_rule = None ):

      columns_names = []
      columns_names.append( y_base_prob )
      if y_prob_rule != None and y_prob_rule != "":
        columns_names.append( y_prob_rule )

      dataset["__TestProb__"] = 1
      for column in columns_names:
        dataset["__TestProb__"] = dataset["__TestProb__"]*(1 - dataset[column])
      dataset["__TestProb__"] = 1 - dataset["__TestProb__"]
      auc = roc_auc_score( dataset[y].values, dataset["__TestProb__"].values )
      return auc


    def setOptimalWeigh( self, auc, probability, delta_probability, delta_probability_phenotypes, odds_ratio, intersection_count ):
      if probability == None:
        self.weigh = None
        return
      elif odds_ratio < 1:
        self.sign = "≥"
      elif odds_ratio > 1:
        self.sign = "<"
      else:
        print( "Error setOptimalWeigh", auc, probability, odds_ratio )
        return
      #self.weigh = auc*100/(intersection_count*intersection_count)
      self.weigh = auc*1/(delta_probability_phenotypes*delta_probability_phenotypes)

    def defineOptimalWeigh( self, probability, auc, base_probability, base_auc, odds_ratio, delta_probability, delta_probability_phenotypes, intersection_count  ):
      #print(auc <= base_auc, abs(auc-base_auc)<0.0001, probability <= base_probability, delta_probability<0.025)
      if auc < base_auc or abs(auc-base_auc)<0.0000 or probability <= base_probability or delta_probability<0.03:
        auc = None
        probability = None
      self.setOptimalWeigh( auc, probability, delta_probability, delta_probability_phenotypes, odds_ratio, intersection_count )


    def getDeltaProbability( self, dataset_union, dataset_rule, dataset_satisfies_rules, y ):
        probability_union = self.getProbability( dataset_union[y] )
        probability_rule = self.getProbability( dataset_rule[y] )
        probability_satisfies_rules = self.getProbability( dataset_satisfies_rules[y] )
        if probability_rule == probability_satisfies_rules:
          return 0
        probability_sum = 1 - (1-probability_rule)*(1-probability_satisfies_rules)
        return abs(probability_sum-probability_union)


    def isStratify( self, dataset, satisfies_rules, y ):
      dataset[self.threshold] = 0
      dataset.loc[ ((dataset[ self.predictor ] < self.value) & (dataset[ satisfies_rules ] == 1)), (self.threshold) ] = 1
      data_crosstab = pd.crosstab( dataset[y], dataset[self.threshold])
      chi2, p_value, df, expected = chi2_contingency(data_crosstab)
      return p_value<0.05


    def isClear( self, dataset, satisfies_rules, y ):
      dataset_a = dataset.loc[ ((dataset[ self.predictor ] < self.value) & (dataset[ satisfies_rules ] == 1)) ]
      if len(dataset_a)>0 and len(dataset_a)==sum(dataset_a[y]):
        return True
      dataset_b = dataset.loc[ ((dataset[ self.predictor ] >= self.value) & (dataset[ satisfies_rules ] == 1)) ]
      if len(dataset_b)>0 and len(dataset_b)==sum(dataset_b[y]):
        return True
      return False


    def getOddsRatio( self, dataset, satisfies_rules, y ):
      if self.isClear( dataset, satisfies_rules, y ):
        dataset_a = dataset.loc[ ((dataset[ self.predictor ] < self.value) & (dataset[ satisfies_rules ] == 1)) ]
        if len(dataset_a)==sum(dataset_a[y]):
          return 1.1
        else:
          return 0.1
      else:
        dataset[self.threshold] = 0
        dataset.loc[ ((dataset[ self.predictor ] < self.value) & (dataset[ satisfies_rules ] == 1)), (self.threshold) ] = 1
        data_crosstab = pd.crosstab( dataset[y], dataset[self.threshold])
        table2x2 = Table2x2(data_crosstab, shift_zeros=False)
        return table2x2.oddsratio
        #a = dataset.loc[ ((dataset[ self.predictor ] < self.value) & (dataset[ satisfies_rules ] == 1)) ]
        #if len(a) > 0:
        #  a = self.getProbability( a[y] )
        #else:
        #  a = 0
        #b = dataset.loc[ ((dataset[ self.predictor ] >= self.value) & (dataset[ satisfies_rules ] == 1)) ]
        #if len(b) > 0:
        #  b = self.getProbability( b[y] )
        #else:
        #  b = 0
        #
        #if a>b:
        #  return 1.1
        #else:
        #  return 0.1


    def getDeltaProbabilityPhenotypes( self, created_phenotypes, dataset, dataset_rule, satisfies_rules, y ):
        result = 1
        for phenotype in created_phenotypes:
          dataset_phenotype = dataset.loc[ (dataset[phenotype.name]>0) ]
          dataset_union = dataset.loc[ ((dataset[phenotype.name]>0) & (dataset[satisfies_rules]>0) & (dataset[self.threshold]>0)) ]
          if len(dataset_union) > 0:
            delta_prob = self.getDeltaProbability( dataset_union, dataset_rule, dataset_phenotype, y )
            result = result + delta_prob
        return result


    def getIntersectionCount( self, created_phenotypes, dataset, satisfies_rules  ):
        result = 1
        for phenotype in created_phenotypes:
          if phenotype.name == "": print("______ERROR_____")
          l = len( dataset.loc[ ((dataset[phenotype.name]>0) & (dataset[satisfies_rules]>0) & (dataset[self.threshold]>0)) ] )
          if l >= self.min_samples:
            result = result + l
        return result


    def fit( self, dataset, y, y_base_prob = "__Prob__", satisfies_rules = "__satisfiesRules__", created_phenotypes = None, risk_factor_counter = 0,  to_print = False ):


      if not self.isStratify( dataset, satisfies_rules, y ):
        return


      odds_ratio = self.getOddsRatio( dataset, satisfies_rules, y )
      dataset[ self.add_rule ] = 0.0


      if odds_ratio > 1:
        dataset[self.threshold] = 0
        dataset.loc[ (dataset[ self.predictor ] < self.value), (self.threshold) ] = 1
      else:
        dataset[self.threshold] = 0
        dataset.loc[ ((dataset[ self.predictor ] >= self.value)), (self.threshold) ] = 1


      dataset_union = dataset.loc[ ((dataset[ self.threshold ] > 0) & (dataset[ satisfies_rules ] > 0)) ]
      if len(dataset_union) < self.min_samples:
        return
      dataset_rule = dataset.loc[ ((dataset[ self.threshold ] > 0)) ]
      probability = self.getProbability( dataset_union[y] )
      dataset.loc[ ((dataset[ self.threshold ] > 0) & (dataset[ satisfies_rules ] > 0)), (self.add_rule) ] = probability
      dataset_satisfies_rules = dataset.loc[ ((dataset[ satisfies_rules ] > 0)) ]


      auc = self.calculateAUC( dataset, dataset[y], y_base_prob, self.add_rule )
      self.auc = auc
      if risk_factor_counter == 0:
        delta_probability = 1
      else:
        delta_probability = self.getDeltaProbability( dataset_union, dataset_rule, dataset_satisfies_rules, y )

      base_probability = self.getProbability( dataset[y] )
      base_auc = self.calculateAUC( dataset, dataset[y], y_base_prob, None )
      intersection_count = self.getIntersectionCount( created_phenotypes, dataset, satisfies_rules )
      delta_probability_phenotypes = self.getDeltaProbabilityPhenotypes( created_phenotypes, dataset, dataset_rule, satisfies_rules, y )

      if to_print: print("probability - ",probability, "base_probability - ", base_probability)
      self.defineOptimalWeigh( probability, auc, base_probability, base_auc, odds_ratio, delta_probability, delta_probability_phenotypes, intersection_count )
      if to_print: print("Weigh - ",self.weigh, "sign - ", self.sign)


    def getRiskFactor( self ):
      risk_factor = RiskFactor( predictor=self.predictor )
      if self.sign == "≥":
        risk_factor.setMinThreshold( min_threshold=self.value )
      elif self.sign == "<":
        risk_factor.setMaxThreshold( max_threshold=self.value )
      return risk_factor


    #def getInfo( self ):
    #  if self.weigh == None:
    #    return self.predictor + " " + self.sign + " {0:.2f} (Weigh - None)".format( float(self.value))
    #  else:
    #    return self.predictor + " " + self.sign + " {0:.2f} (Weigh - {1:.4f})".format( float(self.value), float(self.weigh))


    def __str__(self):
      if self.weigh == None:
        return self.predictor + " " + self.sign + " {0:.2f} (Weigh - None)".format( float(self.value))
      else:
        return self.predictor + " " + self.sign + " {0:.2f} (Weigh - {1:.4f}),  (AUC - {2:.4f})".format( float(self.value), float(self.weigh), float(self.auc))
    def __repr__(self):
      if self.weigh == None:
        return self.predictor + " " + self.sign + " {0:.2f} (Weigh - None)".format( float(self.value))
      else:
        return self.predictor + " " + self.sign + " {0:.2f} (Weigh - {1:.4f}),  (AUC - {2:.4f})".format( float(self.value), float(self.weigh), float(self.auc))

class OptimalCutoffThresholdSearchEngine:

    cutoff_thresholds = []
    optimal_cutoff_threshold = None

    def __init__(self, cutoff_thresholds, min_samples = 50 ):
      self.optimal_cutoff_threshold = None
      self.cutoff_thresholds = []

      for cutoff_threshold in cutoff_thresholds:
        self.cutoff_thresholds.append( CutoffThreshold( value = cutoff_threshold["value"], predictor=cutoff_threshold["predictor"], min_samples = min_samples ) )

    def getOptimalThreshold( self, to_print = False ):

      for cutoff_threshold in self.cutoff_thresholds:
        if cutoff_threshold.weigh != None and (self.optimal_cutoff_threshold == None or cutoff_threshold.weigh > self.optimal_cutoff_threshold.weigh):
          self.optimal_cutoff_threshold = cutoff_threshold
      if to_print: print("\t\t Opimal Cutoff threshold",self.optimal_cutoff_threshold)

    def fit( self, dataset, y, y_base_prob, satisfies_rules, created_phenotypes, risk_factor_counter, to_print = False ):

      for cutoff_threshold in self.cutoff_thresholds:
        cutoff_threshold.fit( dataset, y, y_base_prob, satisfies_rules, created_phenotypes, risk_factor_counter )
        if to_print: print("\t",cutoff_threshold)
      self.getOptimalThreshold()

class Phenotype:

    risk_factor = {}
    cutoff_thresholds = []
    name = ""
    probability = None
    volume = None
    min_samples = None
    weigh = 1
    support = 0
    p_value = 1
    probability_mult_fraction = 0
    max_rule_count = 0
    satisfies_rules = None
    probability_difference = 0.05

    def __init__( self, cutoff_thresholds=[], min_samples = 25, predictors = [], max_rule_count = 4, probability_difference = 0.10 ):
      self.cutoff_thresholds = deepcopy(cutoff_thresholds)
      self.name = ""
      self.probability = None
      self.volume = None
      self.min_samples = min_samples
      self.weigh = 1
      self.max_rule_count = max_rule_count
      self.probability_mult_fraction = 0
      self.support = 0
      self.satisfies_rules = "__satisfiesRules__"
      self.probability_difference = probability_difference
      self.risk_factor = {}
      for column in predictors:
        self.risk_factor[column] = None

    def forciblyCreateRiskFactor( self, predictor, min_threshold, max_threshold ):
      self.risk_factor[ predictor ] =  RiskFactor( predictor=predictor )
      self.risk_factor[ predictor ].setMinThreshold( min_threshold )
      self.risk_factor[ predictor ].setMaxThreshold( max_threshold )
      self.generationName()

    def getInfo( self, dataset  = None, y = None ):
      return self.name + " (probability {0:.2f}, volume {1:.2f}, weigh {2:.2f}, p-value {3:.5f})".format( float(self.probability), float(self.volume), float(self.weigh), float(self.p_value) )

    def createOppositeRiskFactor( self, risk_factor, dataset, y ):
      new_risk_factor = RiskFactor( predictor=risk_factor.predictor )
      new_risk_factor.setMinThreshold( risk_factor.max_threshold )
      new_risk_factor.setMaxThreshold( risk_factor.min_threshold )
      new_risk_factor.setMaxThreshold( risk_factor.min_threshold )
      return new_risk_factor

    def getNumberOfRiskFactors( self ):
      number_of_risk_factors = 0
      for key in self.risk_factor.keys():
        if self.risk_factor[key] != None:
          number_of_risk_factors = number_of_risk_factors + 1
      return number_of_risk_factors

    def getRiskFactors( self ):
      risk_factors = []
      for key in self.risk_factor.keys():
        if self.risk_factor[key] != None:
          risk_factors.append(self.risk_factor[key])
      return risk_factors

#-------------------------------------------------------------------------------Metrics and Attributes
    def SummPprobability( self, p ):

      if len( p ) > 1:
        res = p[0] + self.get_p( p[1:] )
      else:
        res = p[0]

      if len( p ) > 1:
        res2 = p[0] * self.get_p( p[1:] )
      else:
        res2 = 0
      return res - res2

    def getCutoffThresholdsPredictors( self, cutoff_thresholds, used_predictors ):
      cutoff_thresholds_predictors = []
      for cutoff_threshold in cutoff_thresholds:
        if cutoff_threshold["predictor"] in used_predictors:
          cutoff_thresholds_predictors.append(cutoff_threshold)
      return cutoff_thresholds_predictors

    def updateMetrics( self, dataset, y ):
      self.getP_value( dataset, y )
      cut_dataset = self.cutDataset( dataset )
      self.addColumnToDataset( cut_dataset )
      self.probability = self.getProbability( cut_dataset[y].values )
      self.support = self.getSupport( cut_dataset[y].values, dataset[y].values )
      self.volume = self.getVolume( cut_dataset[y].values )
      self.probability_mult_fraction = self.getProbabilityMultFraction( cut_dataset[y].values, dataset[y].values )
      self.generationName()

    def getP_value( self, dataset, y ):
        self.addColumnToDataset( dataset )
        data_crosstab = pd.crosstab( dataset[y], dataset[ self.name ])
        chi2, p_value, df, expected = chi2_contingency(data_crosstab)
        self.p_value = p_value

    def getVolume( self, y_data ):
      return len( y_data )

    def getProbability( self, y_data ):
      return sum( y_data )/len( y_data )

    def getProbabilityMultFraction( self, y_data, y_data_full ):
      return ((self.getProbability( y_data ))**3) * self.getSupport( y_data, y_data_full )

    def getSupport( self, y_data, y_data_full ):
      return sum( y_data )/sum( y_data_full )

    def generationName( self ):
      name = ""
      for key in self.risk_factor.keys():
        if self.risk_factor[key] != None and name == "":
          name = self.risk_factor[key].name
        elif self.risk_factor[key] != None:
          name = name + " И " + self.risk_factor[key].name
      self.name = name

    def countRiskFactors( self ):
      i = 0
      for key in self.risk_factor.keys():

          if self.risk_factor[key] == None:
            continue
          i = i + 1
      return i

    def removeThreshold( self, value, predictor ):
      for cutoff_threshold in self.cutoff_thresholds:
        if cutoff_threshold["value"] == value and cutoff_threshold["predictor"] == predictor:
          self.cutoff_thresholds.remove( cutoff_threshold )

#-------------------------------------------------------------------------------DataSet

    def cutDataset( self, dataset ):
      for key in self.risk_factor.keys():
        if self.risk_factor[key] != None:
          dataset = self.risk_factor[key].cutDataset( dataset )
      return dataset

    def addColumnToDataset( self, dataset ):
      dataset[self.name] = self.weigh
      for key in self.risk_factor.keys():
        if self.risk_factor[key] != None:
          self.risk_factor[key].assignZeroInvalidValues( dataset, self.name )
      return dataset

    def addColumnSatisfiesRules( self, dataset ):
      dataset[self.satisfies_rules] = 1
      for key in self.risk_factor.keys():
        if self.risk_factor[key] != None:
          self.risk_factor[key].assignZeroInvalidValues( dataset, self.satisfies_rules )
      return dataset

#-------------------------------------------------------------------------------Weigh

    def calculateWeigh( self, dataset, y ):

      dataset = self.cutDataset( dataset )
      self.weigh = 1
      self.addColumnToDataset( dataset )
      self.weigh = self.getProbability( dataset[y].values )
      self.addColumnToDataset( dataset )

    def setWeigh( self, weigh ):
      self.weigh = weigh

#-------------------------------------------------------------------------------Fit

    def fit(self, dataset, y, y_base_prob, created_phenotypes, to_print = False ):
      dataset["__BaseProbRes__"] = dataset[y_base_prob].values
      dataset = self.addColumnSatisfiesRules( dataset )
      risk_factor_counter = 0
      used_predictors = []
      while True:

        if risk_factor_counter < self.max_rule_count:
          octse = OptimalCutoffThresholdSearchEngine( self.cutoff_thresholds, min_samples = self.min_samples )
        else:
          cutoff_thresholds = self.getCutoffThresholdsPredictors( self.cutoff_thresholds, used_predictors )
          octse = OptimalCutoffThresholdSearchEngine( cutoff_thresholds, min_samples = self.min_samples )

        octse.fit( dataset, y, y_base_prob, self.satisfies_rules, created_phenotypes, risk_factor_counter )

        if to_print: print(octse.optimal_cutoff_threshold)

        if octse.optimal_cutoff_threshold == None:
          break
        used_predictors.append( octse.optimal_cutoff_threshold.predictor )

        if  self.risk_factor[ octse.optimal_cutoff_threshold.predictor ] == None:
          self.risk_factor[octse.optimal_cutoff_threshold.predictor] = octse.optimal_cutoff_threshold.getRiskFactor()
        else:
          self.risk_factor[octse.optimal_cutoff_threshold.predictor].modify( octse.optimal_cutoff_threshold )

        dataset = self.addColumnSatisfiesRules( dataset )
        risk_factor_counter = len(self.getRiskFactors())
        if to_print: print(risk_factor_counter)
        if to_print: print(octse)
        self.removeThreshold( octse.optimal_cutoff_threshold.value, octse.optimal_cutoff_threshold.predictor )

      self.updateMetrics( dataset, y )

#-------------------------------------------------------------------------------Questions

    def isStatisticallySignificant( self, a = 0.05 ):
        return self.p_value<=a

    def isPhenotypeEqual( self, phenotype ):
      if self.countRiskFactors() != phenotype.countRiskFactors():
        return False
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None and phenotype.risk_factor[key] == None:
              continue
          elif self.risk_factor[key] != None and phenotype.risk_factor[key] == None:
            return False
          elif self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            return False
          if not self.risk_factor[key].isRiskFaktorEqual( phenotype.risk_factor[key] ):
            return False
      return True

    def isPhenotypeInside( self, phenotype ):
      if self.countRiskFactors() > phenotype.countRiskFactors():
        return False
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None:
              continue
          elif phenotype.risk_factor[key] == None:
              return False
          elif self.risk_factor[key].isRiskFaktorEqual( phenotype.risk_factor[key] ):
              continue
          elif not self.risk_factor[key].isRiskFaktorInside( phenotype.risk_factor[key] ):
            return False
      return True

    def isPhenotypeIntersection( self, phenotype ):
      result = []
      n_a = self.getNumberOfRiskFactors()
      n_b = phenotype.getNumberOfRiskFactors()
      if n_a > n_b:
        n_a = n_b
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] != None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            continue
          if self.risk_factor[key].isRiskFaktorIntersection( phenotype.risk_factor[key] ):
            result.append( key )
      return len(result) == n_a

    def whichPredictorsInside( self, phenotype ):
      result = []
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] != None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            continue
          if self.risk_factor[key].isRiskFaktorInside( phenotype.risk_factor[key] ):
            result.append( key )
      return result

    def whichPredictorsIntersect( self, phenotype ):
      result = []
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] != None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            continue
          if self.risk_factor[key].isRiskFaktorIntersection( phenotype.risk_factor[key] ):
            result.append( key )
      return result

    def whichPredictorsIntersect( self, phenotype ):
      result = []
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] != None and phenotype.risk_factor[key] == None:
            continue
          elif self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            continue
          if self.risk_factor[key].isRiskFaktorIntersection( phenotype.risk_factor[key] ):
            result.append( key )
      return result

    def whatRiskFactorsAreThere( self, phenotype ):
      result = []
      for key in self.risk_factor.keys():
          if self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            result.append( key )
      return result

    def isSynergisticEffect( self, phenotype, dataset, to_print = False ):
      l = len(dataset.loc[ ((dataset[ self.name ] > 0) & (dataset[ phenotype.name ] > 0)) ][y])
      if l < self.min_samples:
        return False
      s = sum(dataset.loc[ ((dataset[ self.name ] > 0) & (dataset[ phenotype.name ] > 0)) ][y])
      sum_weigh = 1 - (1 - self.weigh)*(1 - phenotype.weigh)
      return abs( sum_weigh - (s/l) ) > self.probability_difference

#-------------------------------------------------------------For Del

    def analisPhenotype( self, phenotype ):
      analis_result = {
          "New risk factor":[],
          "Equal risk factor":[],
          "Inside risk factor":[],
      }
      for key in self.risk_factor.keys():
        if self.risk_factor[key] == None and phenotype.risk_factor[key] == None:
            continue
        elif self.risk_factor[key] == None and phenotype.risk_factor[key] != None:
            analis_result["New risk factor"].append( key )
        elif self.risk_factor[key].isRiskFaktorEqual( phenotype.risk_factor[ key ] ):
            analis_result["Equal risk factor"].append( key )
        elif self.risk_factor[key].isRiskFaktorInside( phenotype.risk_factor[ key ] ):
            analis_result["Inside risk factor"].append( key )
      return analis_result

    def unitePhenotype( self, phenotype ):
        self.weigh = self.weigh + phenotype.weigh


    def separateFromPhenotype( self, phenotype ):

      analis_result = self.analisPhenotype( phenotype )

      new_phenotypes = []
      if len( analis_result["Inside risk factor"] ) > 0 and len( analis_result["New risk factor"] ) == 0 and len( analis_result["Equal risk factor"] ) == 0:
        for key in analis_result["Inside risk factor"]:
          self.risk_factor[key].separateFromRiskFactor( phenotype.risk_factor[ key ] )

      elif len( analis_result["Inside risk factor"] ) > 0 and len( analis_result["New risk factor"] ) > 0 and len( analis_result["Equal risk factor"] ) == 0:
        key = analis_result["Inside risk factor"][0]
        self.risk_factor[key].separateFromRiskFactor( phenotype.risk_factor[ key ] )

      elif len( analis_result["Inside risk factor"] ) == 0 and len( analis_result["New risk factor"] ) > 0 and len( analis_result["Equal risk factor"] ) > 0:
        key = analis_result["New risk factor"][0]
        self.risk_factor[key] = self.createOppositeRiskFactor( phenotype.risk_factor[key] )

      elif len( analis_result["Inside risk factor"] ) > 0 and len( analis_result["New risk factor"] ) == 0 and len( analis_result["Equal risk factor"] ) > 0:
        key = analis_result["Inside risk factor"][0]
        self.risk_factor[key].separateFromRiskFactor( phenotype.risk_factor[ key ] )


      phenotype.weigh = phenotype.weigh + self.weigh
      self.generationName()
      return new_phenotypes

    def __lt__(self, other):
        #return self.probability_mult_fraction < other.probability_mult_fraction
        return self.weigh < other.weigh

    def __le__(self, other):
        #return self.probability_mult_fraction <= other.probability_mult_fraction
        return self.weigh <= other.weigh

    def __gt__(self, other):
        #return self.probability_mult_fraction < other.probability_mult_fraction
        return self.weigh < other.weigh

    def __ge__(self, other):
        #return self.probability_mult_fraction >= other.probability_mult_fraction
        return self.weigh >= other.weigh

    def __str__(self):
        return self.name + " (Weigh - {0:.4f})".format( float(self.weigh))
    def __repr__(self):
        return self.name + " (Weigh - {0:.4f})".format( float(self.weigh))

    from copy import deepcopy

class PhenotypeOptimizer:
  predictors = []
  def __init__( self, predictors ):
    self.predictors = predictors

  def unitePhenotypes( self, phenotype_a, phenotype_b ):
    phenotype_a.weigh = phenotype_a.weigh + phenotype_b.weigh

  def createNewPhenotypes( self, phenotype_a, phenotype_b, risk_factor, new_phenotypes  ):

    if phenotype_a.risk_factor[risk_factor].isOpenFromRight() and phenotype_b.risk_factor[risk_factor].isOpenFromRight():
      if phenotype_a.risk_factor[risk_factor].min_threshold != phenotype_b.risk_factor[risk_factor].min_threshold:
        new_phenotypes.append( deepcopy(phenotype_a) )
        new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_a.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].min_threshold )
        new_phenotypes[-1].generationName()
      new_phenotypes.append( deepcopy(phenotype_a) )
      new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].max_threshold )
      new_phenotypes[-1].generationName()
    elif phenotype_a.risk_factor[risk_factor].isOpenFromLeft() and phenotype_b.risk_factor[risk_factor].isOpenFromLeft():
      if phenotype_b.risk_factor[risk_factor].max_threshold != phenotype_a.risk_factor[risk_factor].max_threshold:
        new_phenotypes.append( deepcopy(phenotype_a) )
        new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].max_threshold, phenotype_a.risk_factor[risk_factor].max_threshold )
        new_phenotypes[-1].generationName()
      new_phenotypes.append( deepcopy(phenotype_a) )
      new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].max_threshold )
      new_phenotypes[-1].generationName()
    elif not phenotype_a.risk_factor[risk_factor].isOpen() and not phenotype_b.risk_factor[risk_factor].isOpen():
      if phenotype_a.risk_factor[risk_factor].min_threshold != phenotype_b.risk_factor[risk_factor].min_threshold:
        new_phenotypes.append( deepcopy(phenotype_a) )
        new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_a.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].min_threshold )
        new_phenotypes[-1].generationName()
      new_phenotypes.append( deepcopy(phenotype_a) )
      new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].max_threshold )
      new_phenotypes[-1].generationName()
      if phenotype_b.risk_factor[risk_factor].max_threshold != phenotype_a.risk_factor[risk_factor].max_threshold:
        new_phenotypes.append( deepcopy(phenotype_a) )
        new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].max_threshold, phenotype_a.risk_factor[risk_factor].max_threshold )
        new_phenotypes[-1].generationName()
    elif phenotype_a.risk_factor[risk_factor].isOpen() and not phenotype_b.risk_factor[risk_factor].isOpen():
      if phenotype_a.risk_factor[risk_factor].min_threshold != phenotype_b.risk_factor[risk_factor].min_threshold:
        new_phenotypes.append( deepcopy(phenotype_a) )
        new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_a.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].min_threshold )
        new_phenotypes[-1].generationName()
      new_phenotypes.append( deepcopy(phenotype_a) )
      new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].min_threshold, phenotype_b.risk_factor[risk_factor].max_threshold )
      new_phenotypes[-1].generationName()
      if phenotype_b.risk_factor[risk_factor].max_threshold != phenotype_a.risk_factor[risk_factor].max_threshold:
        new_phenotypes.append( deepcopy(phenotype_a) )
        new_phenotypes[-1].forciblyCreateRiskFactor( risk_factor, phenotype_b.risk_factor[risk_factor].max_threshold, phenotype_a.risk_factor[risk_factor].max_threshold )
        new_phenotypes[-1].generationName()
    else:
      raise "Can`t create new phenotype base on " + phenotype_a.name + " - " + phenotype_b.name

  def seporateIntersectionPenotype( self, phenotype_a, phenotype_b  ):
    phenotype_c = deepcopy( phenotype_a )
    risk_factors = phenotype_c.whichPredictorsIntersect( phenotype_b )
    for risk_factor in risk_factors:
      risk_factor_intersection = phenotype_c.risk_factor[ risk_factor ].extractIntersection( phenotype_b.risk_factor[ risk_factor ] )
      phenotype_c.risk_factor[ risk_factor ] = risk_factor_intersection
    phenotype_c.generationName()
    return phenotype_c

  def seporatePhenotypAFromB( self, phenotype_a, phenotype_b ):
    new_phenotypes = []

    if phenotype_a.isPhenotypeEqual( phenotype_b ):
      new_phenotypes.append( deepcopy(phenotype_a) )
      self.unitePhenotypes( new_phenotypes[0], phenotype_b )

    elif phenotype_a.isPhenotypeInside( phenotype_b )  and phenotype_a.getNumberOfRiskFactors() == phenotype_b.getNumberOfRiskFactors():
      risk_factors = phenotype_a.whichPredictorsInside( phenotype_b )
      phenotypes_for_seporate = []
      phenotypes_for_seporate.append(phenotype_a)
      for risk_factor in risk_factors:
        created_phenotypes = []
        for phenotype_for_seporate in phenotypes_for_seporate:
          if phenotype_for_seporate.risk_factor[ risk_factor ].isRiskFaktorEqual( phenotype_b.risk_factor[ risk_factor ] ):
            continue
          self.createNewPhenotypes( phenotype_for_seporate, phenotype_b, risk_factor, created_phenotypes )
        if len(created_phenotypes)>0:
          phenotypes_for_seporate = created_phenotypes
          new_phenotypes = created_phenotypes

      for new_phenotype in new_phenotypes:
        if new_phenotype.isPhenotypeEqual( phenotype_b ):
          self.unitePhenotypes( new_phenotype, phenotype_b )

    elif phenotype_a.isPhenotypeIntersection( phenotype_b ):

      phenotype_c = self.seporateIntersectionPenotype( phenotype_a, phenotype_b )
      risk_factors = phenotype_b.whichPredictorsInside( phenotype_c )
      phenotypes_for_seporate = [phenotype_b]
      new_phenotypes_b = []
      for risk_factor in risk_factors:
        created_phenotypes = []
        for phenotype_for_seporate in phenotypes_for_seporate:
          if phenotype_for_seporate.risk_factor[ risk_factor ].isRiskFaktorEqual( phenotype_c.risk_factor[ risk_factor ] ):
            continue
          self.createNewPhenotypes( phenotype_for_seporate, phenotype_c, risk_factor, created_phenotypes )
        if len(created_phenotypes)>0:
          phenotypes_for_seporate = created_phenotypes
          new_phenotypes_b = created_phenotypes

      risk_factors = phenotype_a.whichPredictorsInside( phenotype_c )
      phenotypes_for_seporate = [phenotype_a]
      new_phenotypes_a = []
      for risk_factor in risk_factors:
        created_phenotypes = []
        for phenotype_for_seporate in phenotypes_for_seporate:
          if phenotype_for_seporate.risk_factor[ risk_factor ].isRiskFaktorEqual( phenotype_c.risk_factor[ risk_factor ] ):
            continue
          self.createNewPhenotypes( phenotype_for_seporate, phenotype_c, risk_factor, created_phenotypes )
        if len(created_phenotypes)>0:
          phenotypes_for_seporate = created_phenotypes
          new_phenotypes_a = created_phenotypes
      new_phenotypes = new_phenotypes_b + new_phenotypes_a
      first = True
      for new_phenotype in new_phenotypes:
        if new_phenotype.isPhenotypeEqual( phenotype_c ) and first:
          self.unitePhenotypes( new_phenotype, phenotype_c )
          first = False
        elif new_phenotype.isPhenotypeEqual( phenotype_c ) and not first:
          new_phenotypes.remove( new_phenotype )


    if phenotype_a.getNumberOfRiskFactors() != phenotype_b.getNumberOfRiskFactors():
      risk_factors = phenotype_b.getRiskFactors(  )
      for new_phenotype in new_phenotypes:
        if new_phenotype.isPhenotypeEqual( phenotype_b ):
          risk_factors

    return new_phenotypes

class PhenotypeSetOptimizer:

  dataset = None
  y = None
  phenotypes = None
  predictors = None
  cobinations = None

  def __init__( self, phenotypes, dataset, y, predictors ):
    self.dataset = dataset
    self.y = y
    self.phenotypes = phenotypes
    self.predictors = predictors
    self.delCobinations()

  def delCobinations( self ):
    self.cobinations = {  }

  def createBaseStructure( self ):

    for predictor_1 in self.predictors:
      self.cobinations[ predictor_1 ] = { "Phenotypes":[] }
      for predictor_2 in self.predictors:
        self.cobinations[ predictor_1 ][ predictor_2 ] = { "Phenotypes":[] }
        for predictor_3 in self.predictors:
          self.cobinations[ predictor_1 ][ predictor_2 ][ predictor_3 ] = { "Phenotypes":[] }
          for predictor_4 in self.predictors:
            self.cobinations[ predictor_1 ][ predictor_2 ][ predictor_3 ][ predictor_4 ] = { "Phenotypes":[] }
            for predictor_5 in self.predictors:
              self.cobinations[ predictor_1 ][ predictor_2 ][ predictor_3 ][ predictor_4 ][ predictor_5 ] = { "Phenotypes":[] }

  def analis_phenotypes( self ):
    self.delCobinations()
    self.createBaseStructure()

    for phenotype in self.phenotypes:
      riskfactors = phenotype.getRiskFactors()
      place = self.cobinations
      for riskfactor in riskfactors:
        place = place[riskfactor.predictor]
      place["Phenotypes"].append( phenotype )

  def updateDataset( self ):
    for phenotype in self.phenotypes:
      phenotype.updateMetrics( self.dataset, self.y )
      phenotype.calculateWeigh( self.dataset, self.y )
      phenotype.addColumnToDataset( self.dataset )
      phenotype.addColumnToDataset( self.dataset )

  def getInfo( self ):

    for predictor_1 in self.predictors:
      if len( self.cobinations[ predictor_1 ]["Phenotypes"] ) > 0:
        print( "Combination - ", predictor_1 )
        for phenotype in self.cobinations[ predictor_1 ]["Phenotypes"]:
          print( "\t", phenotype.getInfo() )
        print( )

      for predictor_2 in self.predictors:

        if len( self.cobinations[ predictor_1 ][ predictor_2]["Phenotypes"] ) > 0:
          print( "Combination - ", predictor_1, predictor_2 )
          for phenotype in self.cobinations[ predictor_1 ][ predictor_2]["Phenotypes"]:
            print( "\t",phenotype.getInfo() )
          print( )

        for predictor_3 in self.predictors:
          if len( self.cobinations[ predictor_1 ][ predictor_2][ predictor_3 ]["Phenotypes"] ) > 0:
            print( "Combination - ", predictor_1, predictor_2, predictor_3 )
            for phenotype in self.cobinations[ predictor_1 ][ predictor_2][ predictor_3 ]["Phenotypes"]:
              print( "\t",phenotype.getInfo() )
            print( )


  def findAndUniteEqualPhenotypes( self ):
    phenotype_optimizer = PhenotypeOptimizer( self.predictors )
    copy_phenotypes = copy(self.phenotypes)
    delited_phenotypes = []
    for phenotype_a in copy_phenotypes:
      for phenotype_b in copy_phenotypes:
        if phenotype_a == phenotype_b:
          continue
        elif phenotype_a.isPhenotypeEqual( phenotype_b ) and not phenotype_a in delited_phenotypes:
          phenotype_optimizer.unitePhenotypes( phenotype_a, phenotype_b )
          self.phenotypes.remove( phenotype_b )
          delited_phenotypes.append( phenotype_b )
    self.updateDataset()

  def findAndSeporatePhenotypesWithAnyPredictor( self, count_predictors, to_print = False ):
    phenotype_optimizer = PhenotypeOptimizer( self.predictors )
    isAction = True

    while isAction:
      isAction = False
      copy_phenotypes = copy(self.phenotypes)
      delited_phenotypes = []

      for phenotype_a in copy_phenotypes:
        if phenotype_a.getNumberOfRiskFactors() == count_predictors or count_predictors == 0:
          for phenotype_b in copy_phenotypes:
            if phenotype_b.getNumberOfRiskFactors() == count_predictors or count_predictors == 0:

              if phenotype_a == phenotype_b:
                continue

              elif (phenotype_a.isPhenotypeInside( phenotype_b )):
                new_phenotypes = phenotype_optimizer.seporatePhenotypAFromB( phenotype_a, phenotype_b )
                if len(new_phenotypes)>0:

                  self.phenotypes.remove( phenotype_a )
                  self.phenotypes.remove( phenotype_b )
                  if to_print: print("\t",phenotype_a.name)
                  if to_print: print("\t",phenotype_b.name)
                  for new_phenotype in new_phenotypes:
                    self.phenotypes.append(new_phenotype)
                    if to_print: print("\t\t",new_phenotype.getInfo())
                  isAction = True
                  break
                else:
                  pass
        if isAction:
            break

    self.updateDataset()

    from sklearn.metrics import roc_auc_score

class PhenotypeGenerator:

    cutoff_thresholds = []
    phenotypes = []
    min_samples = None
    delta_auc = None
    predictor_percent = None
    base_auc = None
    max_rule_count = None
    probability_difference = None


    def __init__( self, cutoff_thresholds, tries = 100, min_samples = 50, predictor_percent = 0.75, max_rule_count = 3, probability_difference = 0.5  ):
      self.cutoff_thresholds = cutoff_thresholds
      self.predictor_percent = predictor_percent
      self.max_rule_count = max_rule_count
      self.tries = tries
      self.min_samples = min_samples
      self.probability_difference = probability_difference

      self.phenotypes = []
      self.base_auc =  1
      self.delta_auc = 0.0001
      self.y_prob = "__Prob__"


    def cutDataset( self, dataset ):
      for phenotype in self.phenotypes:
        dataset = phenotype.cutDataset( dataset )
      return dataset


    def softCutDataset( self, dataset ):
      for phenotype in self.phenotypes:
        pass
      return dataset


    def getEqualPhenotypesFromPool( self, phenotype ):
        equal_phenotypes = []
        for phenotype_from_pool in self.phenotypes:
          if phenotype_from_pool != phenotype and phenotype_from_pool.isPhenotypeEqual( phenotype ):
            equal_phenotypes.append( phenotype_from_pool )
        return equal_phenotypes


    def getNestedPhenotype( self, phenotype ):
        result = {"new":phenotype,"old":[]}
        for phenotype_from_pool in self.phenotypes:
          if phenotype != phenotype_from_pool and (phenotype_from_pool.isPhenotypeInside( phenotype ) or phenotype.isPhenotypeInside( phenotype_from_pool )):
            result["old"].append(phenotype_from_pool)
        return result


    def verifySetPhenotypes( self, dataset, y, to_print = True ):

      if to_print: print( "Start of verify: len -", len(self.phenotypes) )

      self.base_auc = 0.5
      phenotypes_for_varify = deepcopy( self.phenotypes )
      phenotypes_for_varify.sort( reverse=True )
      self.phenotypes = []
      for phenotype in phenotypes_for_varify:

        if self.isPhenotypeSinergetic(  phenotype, dataset, to_print=to_print ):
          continue
        elif len(self.getNestedPhenotype( phenotype )["old"]) > 0:
          nested_phenotypes = self.getNestedPhenotype( phenotype, to_print = to_print )
          self.replacePhenotype( dataset, nested_phenotypes, to_print = to_print )
        else:
          self.phenotypes.append( phenotype )
          phenotype.addColumnToDataset( dataset )
          metrics = self.measureMetrics( dataset, y )

          if (metrics["auc"] - self.base_auc) > self.delta_auc:
            self.base_auc = metrics["auc"]
            #if to_print: print( "\t\tPhenotype saved,",phenotype.name,"AUC with new phenotype : {1:.4f}".format( self.base_auc, metrics["auc"] ) )
          else:
            self.phenotypes.remove( phenotype )
            if to_print: print( "\t\tPhenotype removed,",phenotype.name )

      if to_print: print( "End of verify: len -", len(self.phenotypes) )


    def removalOfPhenotypes( self, dataset, y, to_print = False ):
      if to_print: print( "Start of cleaning : len -", len(self.phenotypes) )
      self.phenotypes.sort( reverse=False )
      repeat = True
      while repeat:
        repeat = False
        clean_phenotypes = self.phenotypes
        for phenotype in self.phenotypes:
          clean_phenotypes.remove( phenotype )
          metrics = self.measureMetrics( dataset, y )
          if metrics["auc"] < self.base_auc and abs(self.base_auc-metrics["auc"])>self.delta_auc:
            clean_phenotypes.append( phenotype )
          else:
            repeat = True
            self.base_auc = metrics["auc"]
      if to_print: print( "End of cleaning: len -", len(self.phenotypes) )


    def updateYprob( self, dataset ):
        dataset[self.y_prob] = 1
        for phenotype in self.phenotypes:
          dataset[self.y_prob] = dataset[self.y_prob]*(1 - dataset[phenotype.name])
        dataset[self.y_prob] = 1 - dataset[self.y_prob]


    def isPhenotypeSinergetic( self, phenotype, dataset, to_print = False ):
        for ph in self.phenotypes:
          if ph.isSynergisticEffect( phenotype, dataset, to_print ):
            return True
        return False


    def OptimizePhenotypes( self, dataset, y, predictors, to_print = False ):
        if to_print: print( "Start of optimize: len -", len(self.phenotypes) )
        phenotype_set_optimizer = PhenotypeSetOptimizer( self.phenotypes, dataset, y, predictors )
        phenotype_set_optimizer.updateDataset()
        phenotype_set_optimizer.findAndUniteEqualPhenotypes()
        phenotype_set_optimizer.findAndSeporatePhenotypesWithAnyPredictor( 1 )
        phenotype_set_optimizer.findAndSeporatePhenotypesWithAnyPredictor( 2 )
        phenotype_set_optimizer.findAndSeporatePhenotypesWithAnyPredictor( 3 )
        phenotype_set_optimizer.findAndSeporatePhenotypesWithAnyPredictor( 4 )
        phenotype_set_optimizer.findAndSeporatePhenotypesWithAnyPredictor( 5 )
        phenotype_set_optimizer.analis_phenotypes()
        phenotype_set_optimizer.updateDataset()
        self.phenotypes = phenotype_set_optimizer.phenotypes
        if to_print: print( "End of optimize: len -", len(self.phenotypes) )


    def replacePhenotype( self, dataset, nested_phenotypes, to_print = False ):
      nested_phenotypes["new"].addColumnToDataset( dataset )
      self.phenotypes.append( nested_phenotypes["new"] )
      for old_phenotype in nested_phenotypes["old"]:
        self.phenotypes.remove( old_phenotype )
      if self.base_auc > self.measureMetrics( dataset, y )["auc"]:
        self.phenotypes.remove( nested_phenotypes["new"] )
        for old_phenotype in nested_phenotypes["old"]:
          self.phenotypes.append( old_phenotype )
        if to_print: print( "\t\tPhenotype was not added, self.isNestedPhenotype( phenotype )" )
        metrics = self.measureMetrics( dataset, y )
        self.base_auc = metrics["auc"]
        self.updateYprob( dataset )
        return
      metrics = self.measureMetrics( dataset, y )
      if to_print and metrics["auc"]<self.base_auc: print( "\t\t_______ERROR______:NestedPhenotype metrics[\"auc\"]<self.base_auc" )
      self.base_auc = metrics["auc"]
      self.updateYprob( dataset )
      if to_print: print( "\t\tPhenotype was replaced, {0}\n\t\t\t(AUC - {1:.4f})".format( nested_phenotypes["new"], metrics["auc"] ) )



    def reBuildPhenotypes( self, dataset, y, predictors, to_print = False, useOptimizer = False ):
      self.removalOfPhenotypes( dataset, y, to_print = to_print )
      self.verifySetPhenotypes( dataset, y, to_print = to_print )
      if useOptimizer:
        self.OptimizePhenotypes( dataset, y, predictors, to_print = to_print )
        self.removalOfPhenotypes( dataset, y, to_print = to_print )
        self.verifySetPhenotypes( dataset, y, to_print = to_print )
      metrics = self.measureMetrics( dataset, y )
      self.base_auc = metrics["auc"]
      self.updateYprob( dataset )
      print( "\t\t(Base AUC - {0:.4f})\n".format( self.base_auc ) )

    def generationOfPhenotypes( self, dataset, y, predictors, to_print = False ):

      if to_print: print( "Start of generation" )
      self.base_auc = 0.5
      for t in range( 0, self.tries+1 ):
        if t%20 == 0: self.reBuildPhenotypes( dataset, y, predictors, useOptimizer = True, to_print = to_print )

        cutoff_thresholds = sample( self.cutoff_thresholds, int(len(self.cutoff_thresholds)*self.predictor_percent) )
        #cutoff_thresholds = self.cutoff_thresholds
        phenotype = Phenotype( cutoff_thresholds, min_samples = self.min_samples,
                                                  predictors = predictors,
                                                  max_rule_count = self.max_rule_count,
                                                  probability_difference = self.probability_difference )
        phenotype.fit( dataset, y, y_base_prob = self.y_prob, created_phenotypes = self.phenotypes )

        phenotype.updateMetrics( dataset, y )
        phenotype.calculateWeigh( dataset, y )
        phenotype.addColumnToDataset( dataset )

        if    (phenotype.name == ""):
         if to_print: print( "\t\tPhenotype {0} was not generated, - phenotype.name == \"\"".format( t ) )
         continue
        elif    (len( self.getEqualPhenotypesFromPool( phenotype ) ) > 0):
         if to_print: print( "\t\tPhenotype {0} was was not added, len( self.getEqualPhenotypesFromPool".format( t ) )
         continue
        elif len(self.getNestedPhenotype( phenotype )["old"]) > 0:

          nested_phenotypes = self.getNestedPhenotype( phenotype )
          self.replacePhenotype( dataset, nested_phenotypes, to_print = to_print )
        
        elif    (self.isPhenotypeSinergetic( phenotype, dataset, to_print=to_print )):
         if to_print: print( "\t\tPhenotype {0} was was not added, self.isPhenotypeSinergetic".format( t ) )
         continue
        else:
          self.phenotypes.append( phenotype )
          metrics = self.measureMetrics( dataset, y )
          if to_print and metrics["auc"]<self.base_auc: print( "\t\t_______ERROR______:metrics[\"auc\"]<self.base_auc" )
          self.base_auc = metrics["auc"]
          self.updateYprob( dataset )

          if to_print: print( "\t\tPhenotype {0} generated, {1}\n\t\t\t(AUC - {2:.4f})".format( t, phenotype.name, metrics["auc"] ) )
      if to_print: print( "End of generation" )


    def fit( self, dataset, y, to_print = False ):
      dataset = deepcopy(dataset)
      predictors = unique(pd.DataFrame( self.cutoff_thresholds )["predictor"].values)
      self.updateYprob( dataset )
      self.generationOfPhenotypes( dataset, y, predictors, to_print = to_print )
      self.reBuildPhenotypes( dataset, y, predictors, useOptimizer = True, to_print = to_print )
      if to_print: self.getInfo( dataset, y )
      return dataset


    def measureMetrics( self, dataset, y, method = "sum" ):
        self.updateYprob( dataset )
        auc = roc_auc_score( dataset[y].values, dataset[self.y_prob].values )
        return {"auc":auc}


    def predict( self, x_dataset ):
      phenotypes_names = []
      for phenotype in self.phenotypes:
        phenotype.addColumnToDataset( x_dataset )
        phenotypes_names.append( phenotype.name )
      score = x_dataset[ phenotypes_names ].sum(1).values
      return score


    def getInfo( self, dataset = None, y = None ):
      if y != None:
        metrics_sum = self.measureMetrics( dataset, y )
        print( "\n-------Metrics------\nLen -", len(self.phenotypes), "Auc (Sum) - ", metrics_sum["auc"]  )
      for phenotype in self.phenotypes:
        print(phenotype.getInfo())




path = "dataset.xlsx"
dataset = pd.read_excel(path)

y = 'Death'
x = ['SBP', 'HR', 'Killip', 'Age', 'Sex(W)', 'EF LV', 'Cr', 'Neut', 'Glu']

cutoff_thresholds = [
   {"predictor":"SBP","value":77.00000 },
   {"predictor":"SBP","value":92.5 },
   {"predictor":"SBP","value":106.0 },
   {"predictor":"SBP","value":114.0 },

   {"predictor":"HR","value":84.00000 },
   {"predictor":"HR","value":87.00000 },
   {"predictor":"HR","value":93.3 },

   {"predictor":"Killip","value":2 },
   {"predictor":"Killip","value":3 },

   {"predictor":"Age","value":70 },
   {"predictor":"Age","value":73 },
   {"predictor":"Age","value":76 },

   {"predictor":"Sex(W)","value":1 },

   {"predictor":"EF LV","value":33.50000 },
   {"predictor":"EF LV","value":39.00000 },
   {"predictor":"EF LV","value":41.50000 },

   {"predictor":"Cr","value":110.15000 },
   {"predictor":"Neut","value":71.80000 },

   {"predictor":"Glu","value":6.88000 },
   {"predictor":"Glu","value":7.51000 },
   {"predictor":"Glu","value":8.99000 },
   {"predictor":"Glu","value":11.2200080000 },

]

phenotype_generator = PhenotypeGenerator(       cutoff_thresholds,
                                                tries= 500,
                                                min_samples=50,
                                                max_rule_count = 7,
                                                probability_difference = 0.1,
                                                predictor_percent = 0.5  )
dataset_with_phenotypes = phenotype_generator.fit( dataset, y, to_print = True )