from graphviz import Digraph
import os

def generate_flowchart():
    dot = Digraph('PortfolioHealthMonitor', comment='Process Flowchart')
    dot.attr(rankdir='TB', size='10')
    
    # Node attributes
    dot.attr('node', shape='box', style='rounded')
    
    # Nodes
    dot.node('Start', 'Start Program', shape='oval')
    dot.node('Init', 'Initialize Monitor\n(Assets: NVDA, IAU, QQQ\nWindow: 30 days)')
    dot.node('RunAnalysis', 'Call run_analysis()')
    
    # Cluster: Data Acquisition
    with dot.subgraph(name='cluster_0') as c:
        c.attr(label='Data Acquisition & Prep', style='dashed')
        c.node('Download', 'Download Data\n(yf.download, 2y)')
        c.node('LoopAssets', 'Loop Each Asset')
        c.node('GetFeats', 'Calculate Indicators\n(RSI, BBW, ATR, VolOsc, CMF)')
        c.node('CombineFeats', 'Combine Features\n(5-dim DataFrame)')
        c.node('FindCommon', 'Find Common Index')
        
        c.edge('Download', 'LoopAssets')
        c.edge('LoopAssets', 'GetFeats')
        c.edge('GetFeats', 'CombineFeats')
        c.edge('CombineFeats', 'LoopAssets', label='Next Asset')
    
    # Cluster: Rolling Analysis
    with dot.subgraph(name='cluster_1') as c:
        c.attr(label='Rolling Window Analysis', style='dashed')
        c.node('LoopWindow', 'Loop Time Steps')
        c.node('GetDate', 'Get Current Date')
        
        # Sub-cluster: Calculations
        c.node('CalcPort', 'Calculate Portfolio Health\n(Combined Features -> Entropy)')
        c.node('CalcIndiv', 'Calculate Individual Health\n(Each Asset -> Entropy)')
        c.node('Store', 'Store Results')
        
        c.edge('LoopWindow', 'GetDate')
        c.edge('GetDate', 'CalcPort')
        c.edge('GetDate', 'CalcIndiv')
        c.edge('CalcPort', 'Store')
        c.edge('CalcIndiv', 'Store')
        c.edge('Store', 'LoopWindow', label='Next Step')

    dot.node('ProcessResults', 'Create DataFrame\n& Fill Missing Dates (Holidays)')
    dot.node('SaveCSV', 'Save to CSV\n(portfolio_health_monitor_results.csv)')
    
    # Cluster: Visualization
    with dot.subgraph(name='cluster_2') as c:
        c.attr(label='Visualization', style='dashed')
        c.node('Visualize', 'Call visualize()')
        c.node('PlotIndiv', 'Plot 1: Individual Prices\n(Color = Indiv Health)')
        c.node('PlotPort', 'Plot 2: Portfolio Value\n(Color = Port Health)')
        c.node('PlotComp', 'Plot 3: Health Comparison\n(Indiv vs Portfolio Lines)')
        c.node('SaveImg', 'Save Image\n(accurate_portfolio_health_monitor.png)')
        
        c.edge('Visualize', 'PlotIndiv')
        c.edge('Visualize', 'PlotPort')
        c.edge('Visualize', 'PlotComp')
        c.edge('PlotComp', 'SaveImg')

    dot.node('End', 'End Program', shape='oval')

    # Main Edges
    dot.edge('Start', 'Init')
    dot.edge('Init', 'RunAnalysis')
    dot.edge('RunAnalysis', 'Download')
    dot.edge('FindCommon', 'LoopWindow', lhead='cluster_1', ltail='cluster_0') # Logical connection
    dot.edge('LoopWindow', 'ProcessResults', label='Loop Done')
    dot.edge('ProcessResults', 'SaveCSV')
    dot.edge('SaveCSV', 'Visualize')
    dot.edge('SaveImg', 'End')

    # Render
    try:
        output_path = dot.render('portfolio_monitor_flowchart', format='pdf', cleanup=True)
        print(f"Flowchart generated successfully: {output_path}")
        
        # Also generate PNG for easier viewing
        output_path_png = dot.render('portfolio_monitor_flowchart', format='png', cleanup=True)
        print(f"Flowchart generated successfully: {output_path_png}")
        
    except Exception as e:
        print(f"Error rendering flowchart: {e}")
        print("Ensure Graphviz executable is installed and in PATH.")

if __name__ == "__main__":
    generate_flowchart()
